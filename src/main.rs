// HelloPhysics — a "hello, world" 2D physics engine in Rust.
//
// Shaped bodies under gravity, with timed force vectors and collisions,
// rendered with macroquad.
// The engine and the renderer live in separate modules and run on separate
// threads; they only ever talk through the messages in `messages.rs` —
// commands in, snapshots out, no shared mutable state, no locks.
//
// This file only wires everything together: create the channels, start the
// physics thread, run the renderer, then shut down cleanly.
//
// Cmd+click spawns a circle, Cmd+Shift+click a box; a plain click picks the
// body under the cursor as the one you control, Shift+click retires it,
// holding the mouse thrusts toward the cursor, and Cmd+T detonates the
// controlled one — it is destroyed by its own blast, which throws every other
// body away from where it stood. Cmd+R asks (Y/N) before clearing the world,
// and 'h' opens the list of controls.

mod engine;
mod controller;
mod messages;
mod renderer;

use std::sync::mpsc;

use crate::messages::{Command, Snapshot};

#[macroquad::main("HelloPhysics")]
async fn main() {
    // The two halves of the boundary: commands renderer -> engine,
    // snapshots engine -> renderer (capacity 1 = "latest wins").
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (snap_tx, snap_rx) = mpsc::sync_channel::<Snapshot>(1);

    let physics = engine::spawn_physics(cmd_rx, snap_tx);

    // cmd_tx is borrowed so we keep the right to send Command::Quit below.
    renderer::run(&cmd_tx, snap_rx).await;

    // Clean shutdown
    let _ = cmd_tx.send(Command::Quit);
    let _ = physics.join();
}
