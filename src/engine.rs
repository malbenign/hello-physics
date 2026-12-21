//! The simulation side ("the engine").
//!
//! Owns all physics state and runs on its own thread at a fixed 60 Hz tick.
//! Particles live in a generational arena (`World`); the renderer addresses
//! them only by the `EntityId` names published in snapshots. `Particle`,
//! `TimedForce` and the arena are deliberately private to this module:
//! nothing outside can touch the simulation except through `messages`.

use crate::messages::{Command, EntityId, EntitySnapshot, Snapshot};
use macroquad::math::Vec2;
use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Physics tick interval (60 Hz), shared with the renderer so it can render
/// one tick behind.
pub const TICK: Duration = Duration::from_nanos(1_000_000_000 / 60);

/// Particle radius — shared with the renderer so the drawn circle matches
/// the collision size.
pub const RADIUS: f32 = 5.0;

/// Fraction of speed kept when bouncing.
const RESTITUTION: f32 = 0.3;

// ---------- Simulation ----------

#[derive(Clone, Copy)]
struct Particle {
    position: Vec2,
    velocity: Vec2,
    mass: f32,
}

impl Particle {
    fn step(&mut self, accel: Vec2, dt: f32) {
        // Semi-implicit Euler: velocity first, then position.
        self.velocity += accel * dt;
        self.position += self.velocity * dt;
    }

    /// Bounce off the edges of a (width x height) world. `None` bounds
    /// (viewport not yet reported by the renderer) means no walls yet.
    fn bounce(&mut self, bounds: Option<(f32, f32)>) {
        let Some((w, h)) = bounds else { return };

        if self.position.x < RADIUS {
            self.position.x = RADIUS;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        } else if self.position.x > w - RADIUS {
            self.position.x = w - RADIUS;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        }
        if self.position.y < RADIUS {
            self.position.y = RADIUS;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        } else if self.position.y > h - RADIUS {
            self.position.y = h - RADIUS;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        }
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

// ---------- The arena ----------

/// One slot in the arena. A dead slot keeps its generation; recycling
/// bumps it, which is what makes stale `EntityId`s fail to resolve
/// instead of hitting the slot's new occupant.
struct Slot {
    generation: u32,
    alive: bool,
    particle: Particle,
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
    fn spawn(&mut self, particle: Particle, token: u32) -> EntityId {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if !slot.alive {
                slot.generation += 1;
                slot.alive = true;
                slot.particle = particle;
                slot.force = TimedForce::inert();
                slot.token = token;
                return EntityId { index: index as u32, generation: slot.generation };
            }
        }
        self.slots.push(Slot { generation: 0, alive: true, particle, force: TimedForce::inert(), token });
        EntityId { index: (self.slots.len() - 1) as u32, generation: 0 }
    }

    /// Resolve a handle against authoritative state. Stale, recycled, or
    /// unknown handles resolve to `None` — commands addressed to them are
    /// dropped, exactly like dropped snapshots.
    fn resolve(&mut self, id: EntityId) -> Option<&mut Slot> {
        self.slots
            .get_mut(id.index as usize)
            .filter(|s| s.alive && s.generation == id.generation)
    }

    /// One fixed step for every live particle.
    fn step(&mut self, dt: f32, gravity: Vec2, bounds: Option<(f32, f32)>) {
        for slot in self.slots.iter_mut() {
            if !slot.alive {
                continue;
            }
            let mut accel = gravity;
            if slot.force.active() {
                accel += slot.force.acceleration(slot.particle.mass);
                slot.force.elapsed += dt;
            }
            slot.particle.step(accel, dt);
            slot.particle.bounce(bounds);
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
                    position: s.particle.position,
                    velocity: s.particle.velocity,
                    force_active: s.force.active(),
                    force_dir: s.force.direction.normalize_or_zero(),
                    force_mag: s.force.magnitude,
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
        loop {
            // 1. Drain commands from the renderer (no blocking — try_recv)
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    Command::Spawn { position, velocity, token } => {
                        // The engine mints the handle; it surfaces in the
                        // next snapshot — there is no reply channel. The
                        // token is echoed back on the entity, never read.
                        world.spawn(Particle { position, velocity, mass: 1.0 }, token);
                    }
                    Command::ApplyForce { entity, direction, magnitude, duration } => {
                        // Relight this entity's force. A stale or unknown
                        // handle resolves to nothing and is dropped.
                        if let Some(slot) = world.resolve(entity) {
                            slot.force = TimedForce { direction, magnitude, duration, elapsed: 0.0 };
                        }
                    }
                    Command::Viewport { width, height } => bounds = Some((width, height)),
                    Command::Quit => return,
                }
            }

            // 2. One fixed step for every live particle
            world.step(dt, gravity, bounds);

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
