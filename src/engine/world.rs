//! The generational arena: `Slot`, `World`, and the simulation step.

use crate::messages::{BandSpec, BandSnapshot, Endpoint, EntityId, EntitySnapshot, Snapshot};
use macroquad::math::Vec2;

use super::band::{tension, Band};
use super::body::{half_extents, Body};
use super::collision::collide_pair;
use super::{CORRECTION_PERCENT, PENETRATION_SLOP, RADIAL_MIN_DISTANCE, RESTITUTION};

/// One slot in the arena. A dead slot keeps its generation; recycling
/// bumps it, which is what makes stale `EntityId`s fail to resolve
/// instead of hitting the slot's new occupant.
pub struct Slot {
    pub generation: u32,
    pub alive: bool,
    pub body: Body,
    /// Client-chosen correlation label, echoed verbatim in snapshots.
    /// The engine stores and copies it, never reads it.
    pub token: u32,
}

/// The world: an arena of slots, owned exclusively by the physics thread.
/// Outside observers only ever see `EntityId` names and `Snapshot`s.
///
/// Bands live BESIDE the arena, not in it: a band has no position or
/// velocity of its own, so it is not a body — it is a relation between
/// two attachment points, identified by its endpoint pair.
pub struct World {
    pub slots: Vec<Slot>,
    pub bands: Vec<Band>,
}

impl World {
    pub fn new() -> Self {
        Self { slots: Vec::new(), bands: Vec::new() }
    }

    /// Mint a handle: reuse a dead slot (bumping its generation) or
    /// append a new one. `token` is the client's correlation label for
    /// this request — stored only so snapshots can echo it back.
    pub fn spawn(&mut self, body: Body, token: u32) -> EntityId {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if !slot.alive {
                slot.generation += 1;
                slot.alive = true;
                slot.body = body;
                slot.token = token;
                return EntityId { index: index as u32, generation: slot.generation };
            }
        }
        self.slots.push(Slot { generation: 0, alive: true, body, token });
        EntityId { index: (self.slots.len() - 1) as u32, generation: 0 }
    }

    /// Retire one body. The slot goes dead and KEEPS its generation.
    ///
    /// Every band touching it dies with it: pulling at a corpse is worse
    /// than no band, and the app's hold simply finds nothing to drag until
    /// it settles.
    pub fn despawn(&mut self, entity: EntityId) {
        if let Some(slot) = self.resolve(entity) {
            slot.alive = false;
        }
        self.bands.retain(|band| band.a.entity != entity && band.b.entity != entity);
    }

    /// Retire every body at once — the world, reset.
    pub fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.alive = false;
        }
        self.bands.clear();
    }

    /// String a band between two attachment points. Both endpoints must
    /// resolve; a stale or unknown handle drops the whole request, like
    /// every other command. Attaching an already-banded pair REPLACES its
    /// spec — the retune channel — and identity is the entity pair in
    /// either order, so offsets are not part of it.
    pub fn attach(&mut self, a: Endpoint, b: Endpoint, spec: BandSpec) {
        if self.peek(a.entity).is_none() || self.peek(b.entity).is_none() {
            return;
        }
        match self.bands.iter_mut().find(|band| Self::same_pair(band, a.entity, b.entity)) {
            Some(band) => band.spec = spec,
            None => self.bands.push(Band { a, b, spec }),
        }
    }

    /// Release the band between two entities. A pair that is not banded is
    /// a no-op, like every other command against a missing target.
    pub fn detach(&mut self, a: EntityId, b: EntityId) {
        self.bands.retain(|band| !Self::same_pair(band, a, b));
    }

    /// Whether a band runs between these two entities, in either order: a
    /// pair is unordered, so (anchor, body) and (body, anchor) are the
    /// same band.
    fn same_pair(band: &Band, x: EntityId, y: EntityId) -> bool {
        (band.a.entity == x && band.b.entity == y) || (band.a.entity == y && band.b.entity == x)
    }

    /// Read-only resolve: a band needs positions and inverse masses, not
    /// mutation, and `resolve` takes `&mut self` because it hands out
    /// `&mut Slot`.
    fn peek(&self, id: EntityId) -> Option<&Slot> {
        self.slots
            .get(id.index as usize)
            .filter(|s| s.alive && s.generation == id.generation)
    }

    /// Resolve a handle against authoritative state.
    pub fn resolve(&mut self, id: EntityId) -> Option<&mut Slot> {
        self.slots
            .get_mut(id.index as usize)
            .filter(|s| s.alive && s.generation == id.generation)
    }

    /// One fixed step for every live body, subdivided to prevent tunneling.
    ///
    /// Fast bodies can travel further than a smaller body's size in a single
    /// tick, causing them to pass through without any overlap being detected
    /// (the "tunneling" problem). To prevent this, we compute the maximum
    /// per-body displacement and subdivide the tick so that no body moves
    /// more than the smallest body's half-extent per substep. Slow bodies
    /// are unaffected: when no body is fast, `substeps` is 1 and the step is
    /// identical to a single-pass integration.
    pub fn step(&mut self, dt: f32, gravity: Vec2, bounds: Option<(f32, f32)>) {
        let substeps = self.desired_substeps(dt);
        let sub_dt = dt / substeps as f32;
        for _ in 0..substeps {
            self.integrate(gravity, sub_dt);
            self.collide();
            self.bounce_all(bounds);
        }
    }

    /// How many substeps to use for a tick of duration `dt`.
    ///
    /// A body at velocity *v* moves *v \* dt* pixels per tick. Tunneling
    /// happens when that displacement exceeds the target body's size. We
    /// bound the per-substep displacement to the smallest half-extent among
    /// all live bodies, so no body can skip over another.
    fn desired_substeps(&self, dt: f32) -> u32 {
        let mut max_displacement: f32 = 0.0;
        let mut min_half_extent: f32 = f32::MAX;

        for slot in self.slots.iter() {
            // Markers are skipped too: nothing collides with them, so
            // their size sets no tunneling budget and their motion none.
            if !slot.alive || slot.body.immovable || slot.body.marker {
                continue;
            }
            let disp = slot.body.velocity.length() * dt;
            if disp > max_displacement {
                max_displacement = disp;
            }
            let half = half_extents(slot.body.shape);
            let smallest_axis = half.x.min(half.y);
            if smallest_axis < min_half_extent {
                min_half_extent = smallest_axis;
            }
        }

        // No movable bodies or no bodies at all: single step.
        if min_half_extent == f32::MAX || max_displacement <= min_half_extent {
            return 1;
        }

        // Cap at a reasonable ceiling so an absurdly fast body doesn't
        // explode the loop. 8 substeps at 60 Hz is already very fine-grained.
        let needed = (max_displacement / min_half_extent).ceil() as u32;
        needed.min(8)
    }

    /// Integrate all bodies by `dt`: gravity, bands, damping, position.
    fn integrate(&mut self, gravity: Vec2, dt: f32) {
        // Band tension joins gravity in the acceleration accumulation —
        // computed per substep, so the pull exists in the simulation
        // BETWEEN frames: a standing force, not one that has to be
        // re-sent every frame to keep acting.
        let band_accels = self.band_accelerations();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if !slot.alive || slot.body.immovable {
                continue;
            }
            let accel = gravity + band_accels[index];
            slot.body.step(accel, dt);
        }
    }

    /// The acceleration each body gets from every band, indexed by slot.
    ///
    /// A band is a force, not an impulse: the tension is turned into
    /// acceleration by each body's OWN inverse mass, so a light body swings
    /// and a heavy one crawls — and an immovable endpoint (the dragged
    /// anchor) takes nothing, with no special case. The two ends are pulled
    /// equal and opposite along the band's axis; a slack band (or one
    /// collapsed to zero separation, where there is no direction)
    /// contributes nothing.
    fn band_accelerations(&self) -> Vec<Vec2> {
        let mut accels = vec![Vec2::ZERO; self.slots.len()];
        for band in &self.bands {
            let (Some(sa), Some(sb)) = (self.peek(band.a.entity), self.peek(band.b.entity)) else {
                // An endpoint died between attach and now — lifecycle
                // should have removed the band already; this is the
                // defensive skip, not the rule.
                continue;
            };
            let delta = (sb.body.position + band.b.offset) - (sa.body.position + band.a.offset);
            let dist = delta.length();
            let force = tension(dist, &band.spec);
            if dist == 0.0 || force == 0.0 {
                continue;
            }
            let dir = delta / dist;
            accels[band.a.entity.index as usize] += dir * (force * sa.body.inv_mass());
            accels[band.b.entity.index as usize] -= dir * (force * sb.body.inv_mass());
        }
        accels
    }

    /// Bounce all bodies off the world bounds.
    fn bounce_all(&mut self, bounds: Option<(f32, f32)>) {
        for slot in self.slots.iter_mut() {
            if slot.alive && !slot.body.immovable {
                slot.body.bounce(bounds);
            }
        }
    }

    fn collide(&mut self) {
        let n = self.slots.len();
        for i in 0..n {
            // A marker body collides with nothing: it is a point the app
            // stands in for, not an obstacle. Skip its whole row — no
            // impulse, no positional correction, in either direction.
            if !self.slots[i].alive || self.slots[i].body.marker {
                continue;
            }
            for j in (i + 1)..n {
                if !self.slots[j].alive || self.slots[j].body.marker {
                    continue;
                }
                let mut a = self.slots[i].body;
                let mut b = self.slots[j].body;
                let Some(contact) = collide_pair(a.shape, a.position, b.shape, b.position) else {
                    continue;
                };

                let inv_a = a.inv_mass();
                let inv_b = b.inv_mass();
                let closing = (b.velocity - a.velocity).dot(contact.normal);
                if closing < 0.0 {
                    let impulse = contact.normal * (-(1.0 + RESTITUTION) * closing / (inv_a + inv_b));
                    a.velocity -= impulse * inv_a;
                    b.velocity += impulse * inv_b;
                }

                let shift = contact.normal
                    * ((contact.depth - PENETRATION_SLOP).max(0.0) * CORRECTION_PERCENT / (inv_a + inv_b));
                a.position -= shift * inv_a;
                b.position += shift * inv_b;

                self.slots[i].body = a;
                self.slots[j].body = b;
            }
        }
    }

    /// Push every live body away from (or towards) a POINT.
    pub fn radial(&mut self, origin: Vec2, strength: f32, away: bool) {
        for slot in self.slots.iter_mut() {
            if !slot.alive || slot.body.immovable {
                continue;
            }
            let delta = slot.body.position - origin;
            let distance = delta.length().max(RADIAL_MIN_DISTANCE);
            let sign = if away { 1.0 } else { -1.0 };
            slot.body.velocity += delta / distance * (sign * strength / (distance * slot.body.mass));
        }
    }

    /// Publish the whole world.
    pub fn publish(&self) -> Snapshot {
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
                    token: s.token,
                    marker: s.body.marker,
                })
                .collect(),
            bands: self
                .bands
                .iter()
                .map(|band| BandSnapshot { a: band.a, b: band.b })
                .collect(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::Shape;
    use super::super::body::area;
    use super::super::DENSITY;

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
        assert!(world.resolve(b).is_none());
        assert!(world.resolve(a).is_some());
        assert!(world.resolve(c).is_some());
        assert_eq!(world.publish().entities.len(), 2);
    }

    #[test]
    fn despawning_twice_is_harmless() {
        let mut world = World::new();
        let id = probe(&mut world, 1);
        world.despawn(id);
        world.despawn(id);
        assert!(world.resolve(id).is_none());
        assert!(world.publish().entities.is_empty());
    }

    #[test]
    fn stale_handles_are_ignored_by_both_commands() {
        let mut world = World::new();
        probe(&mut world, 1);
        let ghost = EntityId { index: 42, generation: 0 };
        world.despawn(ghost);
        world.clear();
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
        assert_eq!(world.slots.len(), 5);
        assert!(world.slots.iter().all(|s| !s.alive));
    }

    #[test]
    fn clear_leaves_handles_unresolvable() {
        let mut world = World::new();
        let before = probe(&mut world, 1);
        world.clear();
        assert!(world.resolve(before).is_none());
        let after = world.spawn(Body::new(Shape::Circle { radius: 5.0 }, Vec2::ZERO, Vec2::ZERO), 2);
        assert!(world.resolve(before).is_none());
        assert!(world.resolve(after).is_some());
    }

    #[test]
    fn spawn_after_clear_is_a_normal_body() {
        let mut world = World::new();
        probe(&mut world, 1);
        world.clear();
        let id = world.spawn(Body::new(Shape::Box { half_extents: Vec2::new(5.0, 5.0) }, Vec2::ZERO, Vec2::ZERO), 2);
        let snap = world.publish();
        assert_eq!(snap.entities.len(), 1);
        assert_eq!(snap.entities[0].id, id);
        assert_eq!(snap.entities[0].token, 2);
    }
    fn body_at(world: &mut World, position: Vec2, radius: f32, token: u32) -> EntityId {
        let body = Body::new(Shape::Circle { radius }, position, Vec2::ZERO);
        world.spawn(body, token)
    }

    #[test]
    fn radial_pushes_every_body_away_from_the_origin() {
        let mut world = World::new();
        let right = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        let above = body_at(&mut world, Vec2::new(0.0, -50.0), 5.0, 2);
        let left = body_at(&mut world, Vec2::new(-25.0, 0.0), 5.0, 3);
        world.radial(Vec2::ZERO, 2.0e5, true);
        let mut kicked = |id: EntityId| world.resolve(id).unwrap().body.velocity;
        assert!(kicked(right).normalize().dot(Vec2::X) > 0.99);
        assert!(kicked(above).normalize().dot(-Vec2::Y) > 0.99);
        assert!(kicked(left).normalize().dot(-Vec2::X) > 0.99);
    }

    #[test]
    fn radial_can_pull_as_well_as_push() {
        let mut blow = World::new();
        body_at(&mut blow, Vec2::new(100.0, 0.0), 5.0, 1);
        body_at(&mut blow, Vec2::new(0.0, -50.0), 5.0, 2);
        blow.radial(Vec2::ZERO, 2.0e5, true);
        let mut suck = World::new();
        let out = body_at(&mut suck, Vec2::new(100.0, 0.0), 5.0, 1);
        let up = body_at(&mut suck, Vec2::new(0.0, -50.0), 5.0, 2);
        suck.radial(Vec2::ZERO, 2.0e5, false);
        let blown = blow.publish().entities[0].velocity;
        let sucked = suck.resolve(out).unwrap().body.velocity;
        assert!(blown.x > 0.0 && sucked.x < 0.0);
        assert!((blown.length() - sucked.length()).abs() < 1.0);
        assert!(suck.resolve(up).unwrap().body.velocity.y > 0.0);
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
        assert!((near_v / far_v - 10.0).abs() < 1e-3);
        assert!(near_v.is_finite() && far_v.is_finite());
    }

    #[test]
    fn radial_kick_is_divided_by_mass() {
        let mut world = World::new();
        let light = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        let heavy = body_at(&mut world, Vec2::new(-100.0, 0.0), 20.0, 2);
        world.radial(Vec2::ZERO, 2.0e5, true);
        let mut speed = |id: EntityId| world.resolve(id).unwrap().body.velocity.length();
        let m_light = DENSITY * area(Shape::Circle { radius: 5.0 });
        let m_heavy = DENSITY * area(Shape::Circle { radius: 20.0 });
        let lv = speed(light);
        let hv = speed(heavy);
        assert!((lv - 2.0e5 / (100.0 * m_light)).abs() < 1.0);
        assert!((hv - 2.0e5 / (100.0 * m_heavy)).abs() < 1.0);
        assert!(lv > hv * 3.0);
    }

    #[test]
    fn radial_clamps_a_body_sitting_on_the_origin() {
        let mut world = World::new();
        let on_top = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let away = body_at(&mut world, Vec2::new(0.0, 100.0), 5.0, 2);
        world.radial(Vec2::ZERO, 2.0e5, true);
        let v = world.resolve(on_top).unwrap().body.velocity;
        assert!(v.is_finite());
        assert!(v.length() < world.resolve(away).unwrap().body.velocity.length());
    }

    #[test]
    fn radial_leaves_immovable_bodies_alone() {
        let mut world = World::new();
        let pinned = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        if let Some(slot) = world.resolve(pinned) { slot.body.immovable = true; }
        let free = body_at(&mut world, Vec2::new(-100.0, 0.0), 5.0, 2);
        world.radial(Vec2::ZERO, 2.0e5, true);
        assert_eq!(world.resolve(pinned).unwrap().body.velocity, Vec2::ZERO);
        assert!(world.resolve(free).unwrap().body.velocity.length() > 0.0);
    }

    #[test]
    fn radial_knows_nothing_about_handles() {
        let mut world = World::new();
        body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 1);
        world.radial(Vec2::ZERO, 2.0e5, true);
        assert_eq!(world.publish().entities.len(), 1);
        assert!(world.publish().entities[0].velocity.length() > 0.0);
    }

    #[test]
    fn radial_launches_bodies_before_any_step() {
        let mut world = World::new();
        let above = body_at(&mut world, Vec2::new(0.0, -100.0), 5.0, 1);
        world.radial(Vec2::ZERO, 2.0e5, true);
        assert!(world.resolve(above).unwrap().body.velocity.y < 0.0);
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        let moved = world.resolve(above).unwrap().body.position;
        assert!(moved.y < -100.0);
    }

    // --- Tunneling prevention tests ---

    #[test]
    fn a_fast_body_does_not_tunnel_through_a_close_one() {
        // A small fast body (r=2, v=600) heading for a close target (r=2,
        // at x=6). Combined radii = 4. Per-tick displacement ≈ 10 px, so
        // after one tick the bullet is at x≈10, distance to target = 4.
        // collide_pair uses `d2 >= radii*radii`, so at exactly the sum of
        // radii there is NO collision — the bullet tunnels past.
        //
        // With substeps: disp=10, min_half=2, needed=ceil(10/2)=5 substeps.
        // Per-substep disp = 600/300 = 2 px. After substep 2 the bullet
        // is at x=4, distance=2 < 4 — collision caught!
        let mut world = World::new();
        let bullet = Body::new(
            Shape::Circle { radius: 2.0 },
            Vec2::ZERO,
            Vec2::new(600.0, 0.0),
        );
        let target = Body::new(
            Shape::Circle { radius: 2.0 },
            Vec2::new(6.0, 0.0),
            Vec2::ZERO,
        );
        let bullet_id = world.spawn(bullet, 1);
        let target_id = world.spawn(target, 2);

        world.step(1.0 / 60.0, Vec2::ZERO, None);

        let bullet_vel = world.resolve(bullet_id).unwrap().body.velocity;
        let target_pos = world.resolve(target_id).unwrap().body.position;

        // The bullet should have collided: it loses speed or the target
        // is pushed. Without substeps the bullet would fly past at full
        // speed with no interaction.
        let target_moved = target_pos.x > 6.5;
        let bullet_slowed = bullet_vel.x < 500.0;
        assert!(
            target_moved || bullet_slowed,
            "bullet tunneled: vel={:?}, target x={:.1}",
            bullet_vel, target_pos.x
        );
    }

    #[test]
    fn slow_bodies_use_a_single_step() {
        // Verify that normal-speed bodies are unaffected — they get
        // exactly 1 substep, so positions are unchanged.
        let mut world = World::new();
        let body = Body::new(
            Shape::Circle { radius: 5.0 },
            Vec2::ZERO,
            Vec2::new(10.0, 0.0), // gentle speed
        );
        let id = world.spawn(body, 1);
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        // Displacement = 10 * (1/60) ≈ 0.167 px. Way less than the
        // smallest half-extent (5), so substeps = 1.
        let pos = world.resolve(id).unwrap().body.position;
        let expected_x = 10.0 / 60.0; // ≈ 0.167
        assert!((pos.x - expected_x).abs() < 0.01);
    }

    #[test]
    fn desired_substeps_scales_with_speed() {
        let mut world = World::new();
        let body = Body::new(
            Shape::Circle { radius: 5.0 },
            Vec2::ZERO,
            Vec2::new(2000.0, 0.0),
        );
        world.spawn(body, 1);
        let dt = 1.0 / 60.0;
        let substeps = world.desired_substeps(dt);
        // Displacement = 2000 * (1/60) ≈ 33.3 px. Half-extent = 5.
        // 33.3 / 5 ≈ 6.67, ceil = 7. Substeps should be 7.
        assert!(substeps >= 5, "expected substeps >= 5, got {}", substeps);
        assert!(substeps <= 8, "expected substeps <= 8, got {}", substeps);
    }

    // --- Bands ---

    /// The app's tuned band constants — the same numbers the gesture sends.
    fn band_spec() -> BandSpec {
        BandSpec { rest_length: 20.0, k_linear: 5.0, k_cubic: 0.0009 }
    }

    /// An endpoint with no offset: the band holds the body's center.
    fn endpoint(entity: EntityId) -> Endpoint {
        Endpoint { entity, offset: Vec2::ZERO }
    }

    #[test]
    fn a_band_pulls_two_free_bodies_together() {
        // No gravity: the band is the only force, and with equal masses
        // both ends move toward each other by the same amount.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(300.0, 0.0), 5.0, 2);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        let pa = world.resolve(a).unwrap().body.position;
        let pb = world.resolve(b).unwrap().body.position;
        assert!(pa.x > 0.0, "the near end must be pulled toward the far one");
        assert!(pb.x < 300.0, "the far end must be pulled toward the near one");
        let da = pa.x;
        let db = 300.0 - pb.x;
        assert!((da - db).abs() < 0.1, "equal masses must move symmetrically: {da} vs {db}");
    }

    #[test]
    fn a_slack_band_never_pushes() {
        // Two bodies closer than the rest length and NOT touching (sum of
        // radii 10, separation 15): the band is slack and the collision is
        // silent, so nothing at all should move.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(15.0, 0.0), 5.0, 2);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        assert_eq!(world.resolve(a).unwrap().body.position, Vec2::ZERO);
        assert_eq!(world.resolve(b).unwrap().body.position, Vec2::new(15.0, 0.0));
    }

    #[test]
    fn a_teleported_anchor_cannot_launch_the_body() {
        // The repro: an anchor 5000 px away in one frame — a backgrounded,
        // stalled or resized window resuming with the cursor far off, which
        // is exactly one large `Update.position`. The body is at rest, so
        // `desired_substeps` divides a displacement of zero and returns 1:
        // the FULL dt lands against the band's whole tension at once, and
        // the substep cap never sees the acceleration because it reads the
        // velocity the body has BEFORE this tick's force lands.
        //
        // Uncapped the cubic law asks for ~1.1e8 force here and the body
        // leaves at ~1.9M px/s, past x = 32000 in one tick. Capped, the
        // tension is bounded and the body stays inside the world.
        let mut world = World::new();
        let anchor = body_at(&mut world, Vec2::ZERO, 2.0, 1);
        if let Some(slot) = world.resolve(anchor) {
            slot.body.immovable = true;
        }
        let body = body_at(&mut world, Vec2::ZERO, 5.0, 2);
        world.attach(endpoint(anchor), endpoint(body), band_spec());
        // One giant cursor jump, then one tick.
        if let Some(slot) = world.resolve(anchor) {
            slot.body.position = Vec2::new(5000.0, 0.0);
        }
        assert_eq!(world.desired_substeps(1.0 / 60.0), 1, "at rest, one substep");
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        let moved = world.resolve(body).unwrap().body;
        assert!(
            moved.position.x < 1000.0,
            "the body must stay in the world, got x = {}",
            moved.position.x
        );
        assert!(
            moved.velocity.x < 1.0e5,
            "the velocity must stay bounded, got {}",
            moved.velocity.x
        );
        assert!(moved.position.x.is_finite() && moved.velocity.x.is_finite());
    }

    #[test]
    fn an_immovable_anchor_takes_no_kick() {
        // The anchor is dragged by the app, not pulled by the band: its
        // inverse mass is zero, so all of the tension lands on the body.
        let mut world = World::new();
        let anchor = body_at(&mut world, Vec2::ZERO, 2.0, 1);
        if let Some(slot) = world.resolve(anchor) {
            slot.body.immovable = true;
        }
        let body = body_at(&mut world, Vec2::new(300.0, 0.0), 5.0, 2);
        world.attach(endpoint(anchor), endpoint(body), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        assert_eq!(world.resolve(anchor).unwrap().body.position, Vec2::ZERO);
        assert!(world.resolve(body).unwrap().body.position.x < 300.0);
    }

    #[test]
    fn an_offset_moves_the_attachment_point() {
        // The band holds the anchor's OFFSET point, not its center: an
        // anchor at (100, 0) with offset (-200, 0) pulls a body at the
        // origin toward (-100, 0) — away from the anchor's own position.
        let mut world = World::new();
        let anchor = body_at(&mut world, Vec2::new(100.0, 0.0), 2.0, 1);
        if let Some(slot) = world.resolve(anchor) {
            slot.body.immovable = true;
        }
        let body = body_at(&mut world, Vec2::ZERO, 5.0, 2);
        let anchored = Endpoint { entity: anchor, offset: Vec2::new(-200.0, 0.0) };
        world.attach(anchored, endpoint(body), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        // Without the offset the body would have been pulled toward
        // (100, 0) — +x. The offset flips the pull to -x.
        assert!(world.resolve(body).unwrap().body.position.x < 0.0);
    }

    #[test]
    fn a_band_between_two_immovable_bodies_does_nothing() {
        // Neither end can move, so the tension lands on nobody — and the
        // guard against zero separation keeps the math finite either way.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        for id in [a, b] {
            if let Some(slot) = world.resolve(id) {
                slot.body.immovable = true;
            }
        }
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        assert_eq!(world.resolve(a).unwrap().body.position, Vec2::ZERO);
        assert_eq!(world.resolve(b).unwrap().body.position, Vec2::new(100.0, 0.0));
    }

    #[test]
    fn despawning_an_endpoint_retires_its_bands() {
        // A body can hold more than one band; retiring it retires all of
        // them, on either end — pulling at a corpse is worse than no band.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        let c = body_at(&mut world, Vec2::new(200.0, 0.0), 5.0, 3);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.attach(endpoint(b), endpoint(c), band_spec());
        assert_eq!(world.publish().bands.len(), 2);
        world.despawn(b);
        assert!(world.publish().bands.is_empty());
    }

    #[test]
    fn a_band_survives_a_neighboring_despawn() {
        // Bands belong to their endpoints only: a stranger going away
        // leaves them untouched.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        let stranger = body_at(&mut world, Vec2::new(500.0, 0.0), 5.0, 3);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.despawn(stranger);
        assert_eq!(world.publish().bands.len(), 1);
    }

    #[test]
    fn clear_retires_every_band() {
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.clear();
        assert!(world.publish().bands.is_empty());
        assert!(world.publish().entities.is_empty());
    }

    #[test]
    fn detach_finds_a_band_in_either_order() {
        // A pair is unordered: (a, b) and (b, a) name the same band.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.detach(b, a);
        assert!(world.publish().bands.is_empty());
        // And detaching a pair that was never banded is a no-op.
        world.detach(a, b);
        assert!(world.publish().bands.is_empty());
    }

    #[test]
    fn attaching_an_existing_pair_retunes_it() {
        // Re-attaching does not stack a second band; it replaces the spec
        // of the one already there.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        world.attach(endpoint(a), endpoint(b), band_spec());
        world.attach(
            endpoint(a),
            endpoint(b),
            BandSpec { rest_length: 50.0, k_linear: 1.0, k_cubic: 0.0 },
        );
        assert_eq!(world.bands.len(), 1);
        assert_eq!(world.bands[0].spec.rest_length, 50.0);
    }

    #[test]
    fn attaching_to_a_stale_handle_is_dropped() {
        // One dead end drops the whole request — no half-attached band.
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let ghost = EntityId { index: 42, generation: 0 };
        world.attach(endpoint(a), endpoint(ghost), band_spec());
        assert!(world.publish().bands.is_empty());
    }

    // --- Markers ---

    /// Spawn a body and flag it as a marker — the app's anchor, minus the
    /// gesture. The flag is set on the slot the same way the tests set
    /// `immovable`: the engine sees a flagged body, never a role.
    fn marker_at(world: &mut World, position: Vec2, radius: f32, token: u32) -> EntityId {
        let id = body_at(world, position, radius, token);
        if let Some(slot) = world.resolve(id) {
            slot.body.marker = true;
            slot.body.immovable = true;
        }
        id
    }

    #[test]
    fn a_marker_body_collides_with_nothing() {
        // The anchor's requirement: a body passing through the marker's
        // footprint feels nothing — no impulse, no positional correction.
        // Overlapping bodies (radii 5+5, centers 6 px apart) would shove
        // each other apart along x with no marker; with one, the free body
        // falls straight through and keeps its x exactly.
        let mut world = World::new();
        let marker = marker_at(&mut world, Vec2::ZERO, 5.0, 1);
        let free = body_at(&mut world, Vec2::new(6.0, 0.0), 5.0, 2);
        world.step(1.0 / 60.0, Vec2::new(0.0, 400.0), None);
        let b = world.resolve(free).unwrap().body;
        assert_eq!(b.position.x, 6.0, "the free body must pass straight through");
        assert_eq!(b.velocity.x, 0.0, "no horizontal impulse may land");
        // Gravity still acts on the free body — a marker skips contacts,
        // not the simulation — and the marker itself lives on.
        assert!(b.position.y > 0.0);
        assert!(world.resolve(marker).is_some());
    }

    #[test]
    fn two_plain_bodies_still_collide() {
        // Regression: the marker skip must not touch ordinary contacts. Two
        // overlapping free bodies are pushed apart along x by the positional
        // correction (their closing velocity is zero, so no impulse fires —
        // the separation is the correction, which is what moves them).
        let mut world = World::new();
        let a = body_at(&mut world, Vec2::ZERO, 5.0, 1);
        let b = body_at(&mut world, Vec2::new(6.0, 0.0), 5.0, 2);
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        assert!(world.resolve(a).unwrap().body.position.x < 0.0, "a must be pushed back");
        assert!(world.resolve(b).unwrap().body.position.x > 6.0, "b must be pushed forward");
    }

    #[test]
    fn a_band_still_pulls_a_marker_endpoint() {
        // Bands are forces, not contacts: the marker flag must not make the
        // anchor a dead endpoint. The free body is pulled toward the marker
        // exactly as it would be toward an immovable plain body.
        let mut world = World::new();
        let marker = marker_at(&mut world, Vec2::ZERO, 2.0, 1);
        let body = body_at(&mut world, Vec2::new(300.0, 0.0), 5.0, 2);
        world.attach(endpoint(marker), endpoint(body), band_spec());
        world.step(1.0 / 60.0, Vec2::ZERO, None);
        assert!(world.resolve(body).unwrap().body.position.x < 300.0);
    }

    #[test]
    fn the_snapshot_publishes_the_marker_flag() {
        // The renderer's invisibility rule reads the flag off the snapshot,
        // so the flag must ride in it — and a plain body must NOT carry it.
        let mut world = World::new();
        let marker = marker_at(&mut world, Vec2::ZERO, 2.0, 1);
        let plain = body_at(&mut world, Vec2::new(100.0, 0.0), 5.0, 2);
        let snap = world.publish();
        let m = snap.entities.iter().find(|e| e.id == marker).unwrap();
        let p = snap.entities.iter().find(|e| e.id == plain).unwrap();
        assert!(m.marker, "the flagged body must publish marker = true");
        assert!(!p.marker, "a plain body must not carry the flag");
    }
}