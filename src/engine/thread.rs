//! The physics thread: owns the `World`, drains commands, publishes snapshots.

use crate::messages::{Command, Snapshot};
use macroquad::math::Vec2;
use std::sync::mpsc::{Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::body::{area, Body};
use super::world::World;
use super::{DENSITY, TICK};

/// Spawn the simulation thread. It owns the `World` (and everything in it)
/// exclusively: drains `Command`s, steps the simulation at a fixed rate,
/// and publishes a `Snapshot` every tick ("latest wins" — never blocks on
/// the renderer).
pub fn spawn_physics(cmd_rx: Receiver<Command>, snap_tx: SyncSender<Snapshot>) -> JoinHandle<()> {
    thread::spawn(move || {
        let dt = TICK.as_secs_f32();
        let gravity = Vec2::new(0.0, 400.0); // screen Y grows downward

        let mut world = World::new();
        let mut bounds: Option<(f32, f32)> = None;

        let mut next = Instant::now();
        let mut paused = false;
        loop {
            // 1. Drain commands (no blocking — try_recv).
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    Command::Spawn { position, velocity, shape, token, marker } => {
                        // The marker flag is born with the body: set here
                        // rather than waiting for an `Update`, so a marker
                        // never exists as a colliding, drawn body.
                        let mut body = Body::new(shape, position, velocity);
                        body.marker = marker;
                        world.spawn(body, token);
                    }
                    Command::Update { entity, shape, immovable, position } => {
                        if let Some(slot) = world.resolve(entity) {
                            if let Some(new_shape) = shape {
                                slot.body.shape = new_shape;
                                slot.body.mass = DENSITY * area(new_shape);
                            }
                            if let Some(pin) = immovable {
                                slot.body.immovable = pin;
                            }
                            if let Some(pos) = position {
                                slot.body.position = pos;
                            }
                        }
                    }
                    Command::AttachBand { a, b, spec } => {
                        world.attach(a, b, spec);
                    }
                    Command::DetachBand { a, b } => {
                        world.detach(a, b);
                    }
                    Command::Radial { origin, strength, away } => {
                        world.radial(origin, strength, away);
                    }
                    Command::Despawn { entity } => {
                        world.despawn(entity);
                    }
                    Command::Clear => {
                        world.clear();
                    }
                    Command::Viewport { width, height } => bounds = Some((width, height)),
                    Command::Pause => paused = true,
                    Command::Resume => paused = false,
                    Command::Quit => return,
                }
            }

            // 2. One fixed step.
            if !paused {
                world.step(dt, gravity, bounds);
            }

            // 3. Publish snapshot. try_send on a capacity-1 channel is
            //    "latest wins": never blocks on a slow consumer.
            let _ = snap_tx.try_send(world.publish());

            // 4. Pace to 60 Hz
            next += TICK;
            let now = Instant::now();
            if next > now {
                thread::sleep(next - now);
            } else {
                next = now;
            }
        }
    })
}