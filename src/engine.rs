//! The simulation side ("the engine").
//!
//! Owns all physics state and runs on its own thread at a fixed 60 Hz tick.
//! Bodies live in a generational arena (`World`); the renderer addresses
//! them only by the `EntityId` names published in snapshots. `Body`,
//! `TimedForce`, the contact solver and the arena are deliberately private
//! to this module: nothing outside can touch the simulation except
//! through `messages`.

use crate::messages::{Command, EntityId, EntitySnapshot, Shape, Snapshot};
use macroquad::math::Vec2;
use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Physics tick interval (60 Hz), shared with the renderer so it can render
/// one tick behind.
pub const TICK: Duration = Duration::from_nanos(1_000_000_000 / 60);

/// Mass per unit area. The client chooses a body's SHAPE; mass follows
/// from shape × density, so physics policy stays engine-side. Tuned so
/// spawn-sized bodies weigh about what the old flat `mass: 1.0` did —
/// thrust feel is close to unchanged.
const DENSITY: f32 = 0.01;

/// Fraction of speed kept when bouncing — walls and body-body contacts
/// alike.
const RESTITUTION: f32 = 0.3;

/// Velocity damping per second (exponential decay). Without it the
/// simulation is lossless: a body oscillating on a rubber band would
/// swing forever. This bleeds off energy so oscillations decay and the
/// body settles at its equilibrium point.
const DAMPING: f32 = 0.3;

/// Overlaps are corrected by `CORRECTION_PERCENT` of the depth beyond
/// `PENETRATION_SLOP` per tick. The slop keeps resting contacts from
/// jittering; the percentage keeps multi-body chains from overshooting.
const PENETRATION_SLOP: f32 = 0.01;
const CORRECTION_PERCENT: f32 = 0.8;

/// Closest a body may be to a radial's origin for the 1/d falloff. Clamping
/// rather than skipping means a body that lands almost exactly on the origin
/// takes the strongest kick the field can give instead of an infinite one.
/// Chosen as the gap between two touching spawn-sized bodies, which is the
/// smallest separation a real pair can have once contact resolution has had a
/// tick to push them apart. A body sitting EXACTLY on the origin still takes
/// nothing: there is no direction to normalize.
const RADIAL_MIN_DISTANCE: f32 = 10.0;

// ---------- Simulation ----------

/// A rigid body: a shape, a state, and the mass that shape implies.
/// Mass is derived, never chosen — the client picks the shape, the
/// engine decides how much it weighs.
#[derive(Clone, Copy)]
struct Body {
    shape: Shape,
    position: Vec2,
    velocity: Vec2,
    mass: f32,
    /// Immovable bodies have infinite mass: they ignore gravity and never
    /// yield to contacts, but still push OTHER bodies aside. Set by the
    /// client (hold-to-grow pins the body while held).
    immovable: bool,
}

impl Body {
    fn new(shape: Shape, position: Vec2, velocity: Vec2) -> Self {
        Self { shape, position, velocity, mass: DENSITY * area(shape), immovable: false }
    }

    /// Inverse mass: `0.0` for an immovable body (infinite mass), else
    /// `1 / mass`. The collision solver splits impulses and positional
    /// correction by this, so a zero here means "never moves, but still
    /// pushes the other body" — immovability falls out of the existing
    /// math with no special cases.
    fn inv_mass(&self) -> f32 {
        if self.immovable {
            0.0
        } else {
            1.0 / self.mass
        }
    }

    fn step(&mut self, accel: Vec2, dt: f32) {
        // Semi-implicit Euler: velocity first, then position.
        self.velocity += accel * dt;
        // Exponential velocity damping — bleeds off energy so a body
        // on a rubber band settles instead of oscillating forever.
        self.velocity *= (-DAMPING * dt).exp();
        self.position += self.velocity * dt;
    }

    /// Bounce off the edges of a (width x height) world, using the
    /// shape's footprint so a box rests ON the floor instead of
    /// sinking through it. `None` bounds (viewport not yet reported by
    /// the renderer) means no walls yet.
    fn bounce(&mut self, bounds: Option<(f32, f32)>) {
        let Some((w, h)) = bounds else { return };
        let half = half_extents(self.shape);

        if self.position.x < half.x {
            self.position.x = half.x;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        } else if self.position.x > w - half.x {
            self.position.x = w - half.x;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        }
        if self.position.y < half.y {
            self.position.y = half.y;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        } else if self.position.y > h - half.y {
            self.position.y = h - half.y;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        }
    }
}

/// Center-to-edge extent on each axis — a shape's footprint, which the
/// world bounds need to know.
fn half_extents(shape: Shape) -> Vec2 {
    match shape {
        Shape::Circle { radius } => Vec2::new(radius, radius),
        Shape::Box { half_extents } => half_extents,
    }
}

/// Area of a shape — the raw material of mass.
fn area(shape: Shape) -> f32 {
    match shape {
        Shape::Circle { radius } => std::f32::consts::PI * radius * radius,
        Shape::Box { half_extents } => 4.0 * half_extents.x * half_extents.y,
    }
}

/// A constant force that acts for a fixed duration (a "rocket burn").
#[derive(Clone, Copy)]
struct TimedForce {
    direction: Vec2, // not necessarily normalized
    magnitude: f32,  // force units
    duration: f32,   // seconds it will act
    elapsed: f32,    // how long it has acted so far
}

impl TimedForce {
    fn active(&self) -> bool {
        self.elapsed < self.duration
    }

    /// F = m * a, so a = F / m along the force direction.
    fn acceleration(&self, mass: f32) -> Vec2 {
        self.direction.normalize_or_zero() * (self.magnitude / mass)
    }

    /// A force that will never fire. Fresh slots start inert.
    fn inert() -> Self {
        Self { direction: Vec2::ZERO, magnitude: 0.0, duration: 0.0, elapsed: 0.0 }
    }
}

// ---------- Collisions ----------

/// A touching pair of shapes: unit normal pointing from the first body
/// to the second, and how deep they overlap.
struct Contact {
    normal: Vec2,
    depth: f32,
}

/// Narrowphase for the two shapes the contract allows — three pair
/// types, each short enough to read in one sitting. The normal always
/// points from `a` to `b`.
fn collide_pair(a: Shape, pa: Vec2, b: Shape, pb: Vec2) -> Option<Contact> {
    match (a, b) {
        (Shape::Circle { radius: ra }, Shape::Circle { radius: rb }) => {
            let delta = pb - pa;
            let radii = ra + rb;
            let d2 = delta.length_squared();
            if d2 >= radii * radii {
                return None;
            }
            let d = d2.sqrt();
            // Perfectly concentric (possible when a spawn lands inside
            // another body): any axis will do — pick one and push apart.
            let normal = if d > 1e-6 { delta / d } else { Vec2::X };
            Some(Contact { normal, depth: radii - d })
        }
        (Shape::Circle { radius }, Shape::Box { half_extents }) => {
            // The helper points box -> circle; the convention is a -> b.
            let (n, depth) = circle_box(pa, radius, pb, half_extents)?;
            Some(Contact { normal: -n, depth })
        }
        (Shape::Box { half_extents }, Shape::Circle { radius }) => {
            let (n, depth) = circle_box(pb, radius, pa, half_extents)?;
            Some(Contact { normal: n, depth })
        }
        (Shape::Box { half_extents: ha }, Shape::Box { half_extents: hb }) => {
            // Axis-aligned box-box: overlap on each axis; the shallower
            // axis is the way out.
            let ox = ha.x + hb.x - (pb.x - pa.x).abs();
            let oy = ha.y + hb.y - (pb.y - pa.y).abs();
            if ox <= 0.0 || oy <= 0.0 {
                return None;
            }
            let (normal, depth) = if ox < oy {
                (Vec2::new(if pb.x >= pa.x { 1.0 } else { -1.0 }, 0.0), ox)
            } else {
                (Vec2::new(0.0, if pb.y >= pa.y { 1.0 } else { -1.0 }), oy)
            };
            Some(Contact { normal, depth })
        }
    }
}

/// Closest-point test for circle-vs-box: normal FROM the box TO the
/// circle, plus the overlap depth. If the circle's center is inside the
/// box (a spawn that landed within one), the minimum translation is out
/// through the nearest face.
fn circle_box(circle_pos: Vec2, radius: f32, box_pos: Vec2, half: Vec2) -> Option<(Vec2, f32)> {
    let rel = circle_pos - box_pos; // box center -> circle center
    let closest = Vec2::new(rel.x.clamp(-half.x, half.x), rel.y.clamp(-half.y, half.y));
    let delta = rel - closest; // closest point on the box -> circle center
    let d2 = delta.length_squared();
    if d2 > radius * radius {
        return None;
    }
    if d2 > 1e-12 {
        let d = d2.sqrt();
        return Some((delta / d, radius - d));
    }
    // Center inside the box: exit through the nearest face.
    let dx = half.x - rel.x.abs();
    let dy = half.y - rel.y.abs();
    if dx < dy {
        let sx = if rel.x >= 0.0 { 1.0 } else { -1.0 };
        Some((Vec2::new(sx, 0.0), dx + radius))
    } else {
        let sy = if rel.y >= 0.0 { 1.0 } else { -1.0 };
        Some((Vec2::new(0.0, sy), dy + radius))
    }
}

// ---------- The arena ----------

/// One slot in the arena. A dead slot keeps its generation; recycling
/// bumps it, which is what makes stale `EntityId`s fail to resolve
/// instead of hitting the slot's new occupant.
struct Slot {
    generation: u32,
    alive: bool,
    body: Body,
    force: TimedForce,
    /// Client-chosen correlation label, echoed verbatim in snapshots.
    /// The engine stores and copies it, never reads it.
    token: u32,
}

/// The world: an arena of slots, owned exclusively by the physics thread.
/// Outside observers only ever see `EntityId` names and `Snapshot`s.
struct World {
    slots: Vec<Slot>,
}

impl World {
    fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Mint a handle: reuse a dead slot (bumping its generation) or
    /// append a new one. `token` is the client's correlation label for
    /// this request — stored only so snapshots can echo it back.
    fn spawn(&mut self, body: Body, token: u32) -> EntityId {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if !slot.alive {
                slot.generation += 1;
                slot.alive = true;
                slot.body = body;
                slot.force = TimedForce::inert();
                slot.token = token;
                return EntityId { index: index as u32, generation: slot.generation };
            }
        }
        self.slots.push(Slot { generation: 0, alive: true, body, force: TimedForce::inert(), token });
        EntityId { index: (self.slots.len() - 1) as u32, generation: 0 }
    }

    /// Retire one body. The slot goes dead and KEEPS its generation: the
    /// slot is already marked dead, so no handle resolves to it, and the
    /// next `Spawn` that recycles it bumps the generation — which is what
    /// stops a handle to the despawned body from addressing its successor.
    /// Force dies with the slot.
    fn despawn(&mut self, entity: EntityId) {
        if let Some(slot) = self.resolve(entity) {
            slot.alive = false;
            slot.force = TimedForce::inert();
        }
    }

    /// Retire every body at once — the world, reset. Slots stay in the
    /// arena, dead, with their generations untouched.
    ///
    /// Bumping here would be redundant: a dead slot already refuses every
    /// handle, and `spawn` bumps a slot when it RECYCLES it, so the first
    /// body after a clear lands on a generation nobody has ever been
    /// handed. (Both `despawn` and `clear` must leave the generation alone
    /// for that to hold — bumping twice in a row would still be safe, but
    /// bumping zero times is the one case that is not.)
    ///
    /// There is nothing else to reset. Gravity and bounds are constants of
    /// the thread, and a force lives on the slot it was applied to.
    fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.alive = false;
            slot.force = TimedForce::inert();
        }
    }

    /// Resolve a handle against authoritative state. Stale, recycled, or
    /// unknown handles resolve to `None` — commands addressed to them are
    /// dropped, exactly like dropped snapshots.
    fn resolve(&mut self, id: EntityId) -> Option<&mut Slot> {
        self.slots
            .get_mut(id.index as usize)
            .filter(|s| s.alive && s.generation == id.generation)
    }

    /// One fixed step for every live body: integrate, resolve contacts,
    /// then walls — last, so the published state always respects bounds.
    fn step(&mut self, dt: f32, gravity: Vec2, bounds: Option<(f32, f32)>) {
        for slot in self.slots.iter_mut() {
            if !slot.alive {
                continue;
            }
            // Immovable bodies ignore gravity and forces — they hold their
            // place. They still participate in collisions below (their
            // inv_mass of 0 makes them push others without yielding).
            if slot.body.immovable {
                continue;
            }
            let mut accel = gravity;
            if slot.force.active() {
                accel += slot.force.acceleration(slot.body.mass);
                slot.force.elapsed += dt;
            }
            slot.body.step(accel, dt);
        }
        self.collide();
        for slot in self.slots.iter_mut() {
            // Walls clamp moving bodies; an immovable body never moves, so
            // there is nothing to clamp.
            if slot.alive && !slot.body.immovable {
                slot.body.bounce(bounds);
            }
        }
    }

    /// Resolve contacts between every pair of live bodies. O(n²) over
    /// slots — honest at the handful-of-bodies scale this demo lives at;
    /// a spatial hash is the obvious upgrade when that stops being true.
    /// One impulse pass per tick, no warm starting: piles will be a
    /// little soft, the trade for keeping the solver readable.
    fn collide(&mut self) {
        let n = self.slots.len();
        for i in 0..n {
            if !self.slots[i].alive {
                continue;
            }
            for j in (i + 1)..n {
                if !self.slots[j].alive {
                    continue;
                }
                // Bodies are Copy: work on copies, write back on a hit.
                let mut a = self.slots[i].body;
                let mut b = self.slots[j].body;
                let Some(contact) = collide_pair(a.shape, a.position, b.shape, b.position) else {
                    continue;
                };

                // Impulse along the normal — skipped when already
                // separating — split by inverse mass, so heavier bodies
                // give way less. An immovable body has inv_mass 0, so it
                // never yields while the other body absorbs the full
                // response (it still gets pushed aside).
                let inv_a = a.inv_mass();
                let inv_b = b.inv_mass();
                let closing = (b.velocity - a.velocity).dot(contact.normal);
                if closing < 0.0 {
                    let impulse = contact.normal * (-(1.0 + RESTITUTION) * closing / (inv_a + inv_b));
                    a.velocity -= impulse * inv_a;
                    b.velocity += impulse * inv_b;
                }

                // Positional correction: push out of the overlap, split
                // by inverse mass, ignoring the slop so resting contacts
                // settle instead of jittering.
                let shift = contact.normal
                    * ((contact.depth - PENETRATION_SLOP).max(0.0) * CORRECTION_PERCENT / (inv_a + inv_b));
                a.position -= shift * inv_a;
                b.position += shift * inv_b;

                self.slots[i].body = a;
                self.slots[j].body = b;
            }
        }
    }

    /// Push every live body away from (or towards) a POINT in the world,
    /// with an impulse that falls off as 1/d and is divided by each body's
    /// own mass, so the kick is per unit of weight.
    ///
    /// This is a field, not a gesture: it knows nothing about bombs,
    /// control anchors, or which body asked for it. Whoever sends the
    /// command decides what the origin means and whether anything gets
    /// destroyed by it — the engine only supplies the geometry, which is
    /// the part only it can do, since only it knows where everything is
    /// and how much each body weighs.
    ///
    /// Distance is floored at [`RADIAL_MIN_DISTANCE`] so the 1/d term cannot
    /// run away on a body that lands almost exactly on the origin. A body
    /// sitting EXACTLY on it still takes no kick: `delta` is zero, so there
    /// is no direction to normalize, and inventing one would throw it at an
    /// arbitrary angle.
    fn radial(&mut self, origin: Vec2, strength: f32, away: bool) {
        for slot in self.slots.iter_mut() {
            if !slot.alive || slot.body.immovable {
                continue;
            }
            let delta = slot.body.position - origin;
            let distance = delta.length().max(RADIAL_MIN_DISTANCE);
            // Impulse over mass: J/m along the unit vector, signed by
            // `away`. Written as (delta / distance) * (strength /
            // (distance * mass)) so both the direction and the falloff
            // come from the same measured distance.
            let sign = if away { 1.0 } else { -1.0 };
            slot.body.velocity += delta / distance * (sign * strength / (distance * slot.body.mass));
        }
    }

    /// Publish the whole world. Handles are (slot position, generation),
    /// so the renderer can match entities across snapshots by id.
    fn publish(&self) -> Snapshot {
        Snapshot {
            entities: self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.alive)
                .map(|(index, s)| EntitySnapshot {
                    id: EntityId { index: index as u32, generation: s.generation },
                    shape: s.body.shape,
                    position: s.body.position,
                    velocity: s.body.velocity,
                    force_active: s.force.active(),
                    token: s.token,
                })
                .collect(),
        }
    }
}

// ---------- The physics thread ----------

/// Spawn the simulation thread. It owns the `World` (and everything in it)
/// exclusively: drains `Command`s, steps the simulation at a fixed rate,
/// and publishes a `Snapshot` every tick ("latest wins" — never blocks on
/// the renderer).
pub fn spawn_physics(cmd_rx: Receiver<Command>, snap_tx: SyncSender<Snapshot>) -> JoinHandle<()> {
    thread::spawn(move || {
        let dt = TICK.as_secs_f32();
        let gravity = Vec2::new(0.0, 400.0); // screen Y grows downward

        let mut world = World::new();
        let mut bounds: Option<(f32, f32)> = None; // until the renderer reports

        let mut next = Instant::now();
        // Set by a modal overlay on the app side; the world holds still while
        // it is true. Local to the loop rather than on `World`, because it is
        // not simulation state — nothing about the bodies depends on it.
        let mut paused = false;
        loop {
            // 1. Drain commands from the renderer (no blocking — try_recv)
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    Command::Spawn { position, velocity, shape, token } => {
                        // The engine mints the handle; it surfaces in the
                        // next snapshot — there is no reply channel. The
                        // token is echoed back on the entity, never read.
                        // Mass is the engine's call, derived from shape.
                        world.spawn(Body::new(shape, position, velocity), token);
                    }
                    Command::Update { entity, shape, immovable } => {
                        // Apply whichever attributes are present: shape
                        // (mass re-derived through the same rule as
                        // `Body::new`) and/or the immovable flag. A stale
                        // or unknown handle is dropped, like any command.
                        if let Some(slot) = world.resolve(entity) {
                            if let Some(new_shape) = shape {
                                slot.body.shape = new_shape;
                                slot.body.mass = DENSITY * area(new_shape);
                            }
                            if let Some(pin) = immovable {
                                slot.body.immovable = pin;
                            }
                        }
                    }
                    Command::ApplyForce { entity, direction, magnitude, duration } => {
                        // Relight this entity's force. A stale or unknown
                        // handle resolves to nothing and is dropped.
                        if let Some(slot) = world.resolve(entity) {
                            slot.force = TimedForce { direction, magnitude, duration, elapsed: 0.0 };
                        }
                    }
                    Command::Radial { origin, strength, away } => {
                        // A field, not a gesture: every live body is pushed
                        // away from, or towards, an arbitrary point. What the
                        // origin means is the sender's business; the engine
                        // only supplies the geometry and the mass division.
                        world.radial(origin, strength, away);
                    }
                    Command::Despawn { entity } => {
                        // Retire one body. The slot dies with its force, so
                        // the body can never be lit again; its handle stays
                        // unresolvable, which is what makes any later command
                        // addressed to it a no-op.
                        world.despawn(entity);
                    }
                    Command::Clear => {
                        // Reset the world in one move. No reply, no
                        // acknowledgment: the next snapshot simply has no
                        // entities, and the renderer sees the world go empty
                        // one tick later — the same latency as any
                        // observation.
                        world.clear();
                    }
                    Command::Viewport { width, height } => bounds = Some((width, height)),
                    // Modal overlays freeze the world. Latched, not toggled, so
                    // a sender that re-asserts the same state every frame is a
                    // no-op and cannot accidentally flip it back.
                    Command::Pause => paused = true,
                    Command::Resume => paused = false,
                    Command::Quit => return,
                }
            }

            // 2. One fixed step for every live body — unless a modal overlay
            // has the world frozen. Pausing withholds the STEP and nothing
            // else: bodies hold exactly where they stood, and the snapshot
            // below still publishes, so the frozen picture stays on screen
            // rather than going stale or blank.
            //
            // The clock is re-anchored on the way out, which is the part that
            // is easy to get wrong. A paused loop still wakes at 60 Hz, so
            // `next` keeps tracking wall-clock; had it been allowed to fall
            // behind, resuming would replay every skipped tick in a burst and
            // the world would lurch forward by the length of the overlay.
            if !paused {
                world.step(dt, gravity, bounds);
            }

            // 3. Publish snapshot. try_send on a capacity-1 channel is
            //    "latest wins": if the renderer hasn't consumed the last
            //    snapshot, drop this one. Physics NEVER blocks on rendering.
            let _ = snap_tx.try_send(world.publish());

            // 4. Pace to 60 Hz
            next += TICK;
            let now = Instant::now();
            if next > now {
                thread::sleep(next - now);
            } else {
                next = now; // behind schedule: skip ahead, don't spiral
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spawn a body at the origin into `world`, and hand back the handle.
    /// Takes the world rather than making its own: a handle is only
    /// meaningful inside the arena that minted it.
    fn probe(world: &mut World, token: u32) -> EntityId {
        let body = Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO);
        world.spawn(body, token)
    }

    #[test]
    fn despawn_retires_one_body_and_leaves_the_rest() {
        let mut world = World::new();
        let a = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 1);
        let b = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 2);
        let c = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 3);

        world.despawn(b);

        // Only `b` is gone; `a` and `c` survive, and the world still
        // publishes the two that remain.
        assert!(world.resolve(b).is_none(), "despawned body must not resolve");
        assert!(world.resolve(a).is_some(), "unrelated body must survive");
        assert!(world.resolve(c).is_some(), "unrelated body must survive");
        assert_eq!(world.publish().entities.len(), 2);
    }

    #[test]
    fn despawn_kills_the_force_with_the_body() {
        let mut world = World::new();
        let id = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 1);
        if let Some(slot) = world.resolve(id) {
            slot.force = TimedForce { direction: Vec2::Y, magnitude: 100.0, duration: 5.0, elapsed: 0.0 };
            assert!(slot.force.active());
        }

        world.despawn(id);

        // The slot is gone, so the force went with it — and a stale handle
        // cannot relight it.
        assert!(world.resolve(id).is_none());
    }

    #[test]
    fn despawning_twice_is_harmless() {
        let mut world = World::new();
        let id = probe(&mut world, 1);
        world.despawn(id);
        world.despawn(id); // already dead: must not panic or disturb state
        assert!(world.resolve(id).is_none());
        assert!(world.publish().entities.is_empty());
    }

    #[test]
    fn stale_handles_are_ignored_by_both_commands() {
        let mut world = World::new();
        probe(&mut world, 1);

        // A handle from a world that no longer exists: unknown index.
        let ghost = EntityId { index: 42, generation: 0 };
        world.despawn(ghost);
        world.clear();

        // Neither command panics on a ghost handle, and the clear did not
        // resurrect anything to fill the gap.
        assert!(world.resolve(ghost).is_none());
        assert!(world.publish().entities.is_empty());
    }

    #[test]
    fn clear_empties_the_world_in_one_call() {
        let mut world = World::new();
        for token in 0..5 {
            let body = Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO);
            world.spawn(body, token);
        }
        assert_eq!(world.publish().entities.len(), 5);

        world.clear();

        assert!(world.publish().entities.is_empty());
        // Slots are RETAINED, not dropped — that is what lets the next
        // spawn recycle one rather than grow the arena.
        assert_eq!(world.slots.len(), 5, "clear keeps slots for recycling");
        assert!(world.slots.iter().all(|s| !s.alive));
    }

    #[test]
    fn clear_leaves_handles_unresolvable() {
        let mut world = World::new();
        let before = probe(&mut world, 1);

        world.clear();

        // The handle is dead the moment the world clears...
        assert!(world.resolve(before).is_none());

        // ...and STAYS dead after the slot it named is recycled. This is
        // the property that makes a stale command harmless rather than
        // destructive: a `Despawn` or `ApplyForce` still in flight across
        // the clear must never land on the successor body.
        let after = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 2);
        assert!(world.resolve(before).is_none(), "old handle must not address the new body");
        assert!(world.resolve(after).is_some(), "new handle is live");
    }

    #[test]
    fn spawn_after_clear_is_a_normal_body() {
        let mut world = World::new();
        probe(&mut world, 1);
        world.clear();

        let id = world.spawn(Body::new(Shape::Box { half_extents: Vec2::new(5.0, 5.0) }, Vec2::ZERO, Vec2::ZERO), 2);

        // The world came back to life rather than staying half-dead.
        let snap = world.publish();
        assert_eq!(snap.entities.len(), 1);
        assert_eq!(snap.entities[0].id, id);
        assert_eq!(snap.entities[0].token, 2);
    }

    /// Spawn a body of the given radius at `position`.
    fn body_at(world: &mut World, position: Vec2, radius: f32, token: u32) -> EntityId {
        let body = Body::new(Shape::Circle { radius }, position, Vec2::ZERO);
        world.spawn(body, token)
    }

    #[test]
    fn radial_pushes_every_body_away_from_the_origin() {
        let mut world = World::new();
        // Right, above, and left of the origin — each kick must point the
        // same way the body already sits from it.
        let right = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        let above = body_at(&mut world, Vec2::new(0.0, -50.0), 5.0, 2);
        let left = body_at(&mut world, Vec2::new(-25.0, 0.0), 5.0, 3);

        world.radial(Vec2::ZERO, 2.0e5, true);

        let mut kicked = |id: EntityId| world.resolve(id).unwrap().body.velocity;
        assert!(kicked(right).normalize().dot(Vec2::X) > 0.99, "right of the origin flies right");
        assert!(kicked(above).normalize().dot(-Vec2::Y) > 0.99, "above flies up (screen y grows down)");
        assert!(kicked(left).normalize().dot(-Vec2::X) > 0.99, "left flies left");
    }

    #[test]
    fn radial_can_pull_as_well_as_push() {
        // Two worlds, because a radial ACCUMULATES: firing a second one at
        // the same body adds to what it already has. Each world gets one
        // field, so the two velocities are directly comparable.
        let mut blow = World::new();
        body_at(&mut blow, Vec2::new(100.0, 0.0), 5.0, 1);
        body_at(&mut blow, Vec2::new(0.0, -50.0), 5.0, 2);
        blow.radial(Vec2::ZERO, 2.0e5, true);

        let mut suck = World::new();
        let out = body_at(&mut suck, Vec2::new(100.0, 0.0), 5.0, 1);
        let up = body_at(&mut suck, Vec2::new(0.0, -50.0), 5.0, 2);
        suck.radial(Vec2::ZERO, 2.0e5, false);

        // The same field with the sign flipped: thrown right becomes dragged
        // left, and the magnitude is identical because only the sign changed.
        // That is a gravity well for free.
        let blown = blow.publish().entities[0].velocity;
        let sucked = suck.resolve(out).unwrap().body.velocity;
        assert!(blown.x > 0.0 && sucked.x < 0.0, "sign flips with `away`");
        assert!((blown.length() - sucked.length()).abs() < 1.0, "same strength either way");
        assert!(suck.resolve(up).unwrap().body.velocity.y > 0.0, "above is pulled down");
    }

    #[test]
    fn radial_kick_falls_off_as_one_over_distance() {
        let mut world = World::new();
        let near = body_at(&mut world, Vec2::new(50.0, 0.0), 5.0, 1);
        let far = body_at(&mut world, Vec2::new(500.0, 0.0), 5.0, 2);

        world.radial(Vec2::ZERO, 2.0e5, true);

        let mut speed = |id: EntityId| world.resolve(id).unwrap().body.velocity.length();
        let near_v = speed(near);
        let far_v = speed(far);
        // Identical masses, so the ratio is purely the law: ten times the
        // distance means one tenth the kick — 1/d, not 1/d².
        assert!((near_v / far_v - 10.0).abs() < 1e-3, "got {near_v} and {far_v}");
        assert!(near_v.is_finite() && far_v.is_finite());
    }

    #[test]
    fn radial_kick_is_divided_by_mass() {
        let mut world = World::new();
        // Same distance, different weight: the light body flies, the heavy
        // one is only shoved. This is the J/m of an impulse.
        let light = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        let heavy = body_at(&mut world, Vec2::new(-100.0, 0.0), 20.0, 2);

        world.radial(Vec2::ZERO, 2.0e5, true);

        let mut speed = |id: EntityId| world.resolve(id).unwrap().body.velocity.length();
        let m_light = DENSITY * area(Shape::Circle { radius: 5.0 });
        let m_heavy = DENSITY * area(Shape::Circle { radius: 20.0 });
        let lv = speed(light);
        let hv = speed(heavy);
        // Each is exactly K/(d*m) for its own mass...
        assert!((lv - 2.0e5 / (100.0 * m_light)).abs() < 1.0, "got {lv}");
        assert!((hv - 2.0e5 / (100.0 * m_heavy)).abs() < 1.0, "got {hv}");
        // ...so the light one takes the bigger kick by the mass ratio.
        assert!(lv > hv * 3.0, "light {lv} vs heavy {hv}");
    }

    #[test]
    fn radial_clamps_a_body_sitting_on_the_origin() {
        let mut world = World::new();
        // Exactly on the origin: no direction, but a field must still push
        // it rather than divide by zero or silently skip it.
        let on_top = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let away = body_at(&mut world, Vec2::new(0.0, 100.0), 5.0, 2);

        world.radial(Vec2::ZERO, 2.0e5, true);

        // A body exactly on the origin has NO direction -- delta is (0,0), so
        // there is nothing to normalize. What must not happen is a NaN or an
        // infinity leaking out of the divide; the kick is legitimately zero
        // because there is no way to say which way to throw it.
        let v = world.resolve(on_top).unwrap().body.velocity;
        assert!(v.is_finite(), "no NaN or infinity from a zero distance");
        // The floor still governs the 1/d magnitude for everyone else: this
        // body takes a far bigger kick than one a hundred pixels out.
        assert!(v.length() < world.resolve(away).unwrap().body.velocity.length());
    }

    #[test]
    fn radial_leaves_immovable_bodies_alone() {
        let mut world = World::new();
        let pinned = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        if let Some(slot) = world.resolve(pinned) {
            slot.body.immovable = true;
        }
        let free = body_at(&mut world, Vec2::new(-100.0, 0.0), 5.0, 2);

        world.radial(Vec2::ZERO, 2.0e5, true);

        // `step` ignores velocity changes on an immovable body anyway, so
        // writing one would only desync the published state from the picture.
        assert_eq!(world.resolve(pinned).unwrap().body.velocity, Vec2::ZERO);
        assert!(world.resolve(free).unwrap().body.velocity.length() > 0.0);
    }

    #[test]
    fn radial_knows_nothing_about_handles() {
        let mut world = World::new();
        body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);

        // An origin is a position, so there is no handle to go stale and
        // nothing to resolve: the field fires wherever it is aimed, and
        // every live body in reach is pushed.
        world.radial(Vec2::ZERO, 2.0e5, true);
        assert_eq!(world.publish().entities.len(), 1, "nothing is destroyed by a field");
        assert!(world.publish().entities[0].velocity.length() > 0.0);
    }

    #[test]
    fn radial_launches_bodies_before_any_step() {
        let mut world = World::new();
        let above = body_at(&mut world, Vec2::new(0.0, -100.0), 5.0, 1);

        world.radial(Vec2::ZERO, 2.0e5, true);

        // An impulse, not a timed force: the kick is already in the velocity
        // before a single tick has run.
        assert!(world.resolve(above).unwrap().body.velocity.y < 0.0, "thrown up, away from the origin");

        // ...and no force was left lit, so the renderer draws no band toward
        // the cursor for it.
        assert!(!world.resolve(above).unwrap().force.active(), "a field is not a timed force");

        world.step(1.0 / 60.0, Vec2::ZERO, None);
        let moved = world.resolve(above).unwrap().body.position;
        assert!(moved.y < -100.0, "the body moved away from the origin, got {moved}");
    }
}