//! The simulation side ("the engine").
//!
//! Owns all physics state and runs on its own thread at a fixed 60 Hz tick.
//! `Particle` and `TimedForce` are deliberately private to this module:
//! nothing outside can touch the simulation except through `messages`.

use crate::messages::{Command, Snapshot};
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

/// Default relight parameters, shared with the renderer so SPACE
/// reproduces the original burn.
pub const DEFAULT_DIRECTION: Vec2 = Vec2::new(1.0, -1.0);
pub const DEFAULT_MAGNITUDE: f32 = 800.0;
pub const DEFAULT_DURATION: f32 = 1.5;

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
}

// ---------- The physics thread ----------

/// Spawn the simulation thread. It owns `Particle`/`TimedForce` exclusively:
/// drains `Command`s, steps the simulation at a fixed rate, and publishes a
/// `Snapshot` every tick ("latest wins" — never blocks on the renderer).
pub fn spawn_physics(cmd_rx: Receiver<Command>, snap_tx: SyncSender<Snapshot>) -> JoinHandle<()> {
    thread::spawn(move || {
        let dt = TICK.as_secs_f32();
        let gravity = Vec2::new(0.0, 400.0); // screen Y grows downward

        let mut particle = Particle {
            position: Vec2::new(100.0, 300.0),
            velocity: Vec2::new(200.0, -50.0),
            mass: 1.0,
        };
        let mut force = TimedForce {
            direction: DEFAULT_DIRECTION,
            magnitude: DEFAULT_MAGNITUDE,
            duration: DEFAULT_DURATION,
            elapsed: 0.0,
        };
        let mut bounds: Option<(f32, f32)> = None; // until the renderer reports

        let mut next = Instant::now();
        loop {
            // 1. Drain commands from the renderer (no blocking — try_recv)
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    Command::ReThrust { direction, magnitude, duration } => {
                        // Relight along the requested vector
                        force.direction = direction;
                        force.magnitude = magnitude;
                        force.duration = duration;
                        force.elapsed = 0.0;
                    }
                    Command::Viewport { width, height } => bounds = Some((width, height)),
                    Command::Quit => return,
                }
            }

            // 2. One fixed step
            let mut accel = gravity;
            if force.active() {
                accel += force.acceleration(particle.mass);
                force.elapsed += dt;
            }
            particle.step(accel, dt);
            particle.bounce(bounds);

            // 3. Publish snapshot. try_send on a capacity-1 channel is
            //    "latest wins": if the renderer hasn't consumed the last
            //    snapshot, drop this one. Physics NEVER blocks on rendering.
            let _ = snap_tx.try_send(Snapshot {
                position: particle.position,
                velocity: particle.velocity,
                force_active: force.active(),
                force_dir: force.direction.normalize_or_zero(),
            });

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
