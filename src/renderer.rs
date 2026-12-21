//! The rendering side.
//!
//! Runs on the main thread (macroquad needs it for the window/OpenGL
//! context). Consumes `Snapshot`s from the engine, interpolates between the
//! last two, and draws. Owns everything window-related: focus, quit
//! detection, and keeping the engine's world bounds in sync with the
//! window size.

use crate::engine::{RADIUS, TICK};
use crate::messages::{Command, EntityId, Snapshot};
use macroquad::prelude::*;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

/// A snapshot tagged with the moment it was received — the raw material
/// for interpolation. (`Snapshot` is `Clone` but not `Copy` — it owns a
/// Vec — so samples are moved or borrowed, never copied.)
#[derive(Clone)]
struct Sample {
    snap: Snapshot,
    at: Instant,
}

/// On macOS, a program launched from a terminal is not the frontmost
/// application: miniquad orders the window front but never activates the
/// app, so the window can open behind other apps' windows. Activate
/// ourselves so `cargo run` puts the window where you can see it.
#[cfg(target_os = "macos")]
#[allow(unexpected_cfgs)] // objc's class! macro trips this check harmlessly
fn activate_app() {
    use objc::{class, msg_send, runtime::Object, sel, sel_impl};
    unsafe {
        let ns_app: *mut Object = msg_send![class!(NSApplication), sharedApplication];
        let _: () = msg_send![ns_app, activateIgnoringOtherApps: true];
    }
}

#[cfg(not(target_os = "macos"))]
fn activate_app() {}

/// Run the render loop until the window close is requested.
///
/// The command channel is borrowed, not moved, so the caller keeps the
/// right to send `Command::Quit` during shutdown.
pub async fn run(cmd_tx: &Sender<Command>, snap_rx: Receiver<Snapshot>) {
    // By default macroquad exits the process when the window closes. We
    // suppress that so the caller can shut the physics thread down cleanly.
    prevent_quit();
    activate_app();

    // Renderer keeps the last two snapshots for interpolation
    let mut older: Option<Sample> = None;
    let mut latest: Option<Sample> = None;

    // 0.0 differs from any real size, so the first iteration reports the
    // viewport to the engine; later iterations catch resizes.
    let mut last_w = 0.0;
    let mut last_h = 0.0;

    // The entity this app's input drives. The engine mints handles and the
    // renderer LEARNS them from snapshots — it never chooses ids. With one
    // particle, selection is simply "the first entity we see"; with many,
    // this becomes a selection policy (e.g. nearest to the cursor).
    let mut controlled: Option<EntityId> = None;
    let mut spawned = false; // the world gets exactly one founding particle

    loop {
        // Keep the physics world in sync with the window size.
        let (w, h) = (screen_width(), screen_height());
        if w != last_w || h != last_h {
            last_w = w;
            last_h = h;
            let _ = cmd_tx.send(Command::Viewport { width: w, height: h });
        }

        // The renderer owns the viewport, so it decides where the world
        // starts: bottom-middle, resting on the floor. The engine mints
        // the entity's handle; we learn it from the next snapshot.
        if !spawned {
            spawned = true;
            let _ = cmd_tx.send(Command::Spawn {
                position: Vec2::new(w / 2.0, h - RADIUS),
                velocity: Vec2::ZERO,
            });
        }

        // Drain ALL pending snapshots, keeping just the last two
        while let Ok(snap) = snap_rx.try_recv() {
            if let Some(prev) = latest {
                older = Some(prev);
            }
            if controlled.is_none() {
                controlled = snap.entities.first().map(|e| e.id);
            }
            latest = Some(Sample {
                snap,
                at: Instant::now(),
            });
        }

        clear_background(Color::new(0.1, 0.1, 0.15, 1.0));

        if let Some(b) = latest.as_ref() {
            // Render ONE TICK BEHIND: at "now - TICK" the state between
            // snapshots is guaranteed complete, so we interpolate rather
            // than guess.
            let render_at = Instant::now() - TICK;
            let stalled = render_at > b.at;

            for e in &b.snap.entities {
                // This entity's position: interpolate against the SAME
                // handle in the older snapshot — matched by id, never by
                // list position, because the engine may recycle slots.
                let pos = if stalled {
                    // Snapshot stalled (dropped/late): extrapolate with velocity
                    e.position + e.velocity * (render_at - b.at).as_secs_f32()
                } else if let Some(a) = &older {
                    match a.snap.entities.iter().find(|o| o.id == e.id) {
                        Some(o) => {
                            let span = (b.at - a.at).as_secs_f32().max(1e-6);
                            let alpha = ((render_at - a.at).as_secs_f32() / span).clamp(0.0, 1.0);
                            o.position.lerp(e.position, alpha)
                        }
                        None => e.position, // appeared since the older snapshot
                    }
                } else {
                    e.position
                };

                // Velocity vector (scaled for visibility)
                let v_tip = pos + e.velocity * 0.3;
                draw_line(pos.x, pos.y, v_tip.x, v_tip.y, 2.0, GREEN);

                // Force arrow while it's active
                if e.force_active {
                    let f_tip = pos + e.force_dir * e.force_mag / 10.0;
                    draw_line(pos.x, pos.y, f_tip.x, f_tip.y, 3.0, RED);
                }
                draw_circle(pos.x, pos.y, RADIUS, SKYBLUE);
            }
        } else {
            draw_text("waiting for first snapshot...", 10.0, 20.0, 20.0, WHITE);
        }

        draw_text("HOLD LEFT CLICK = thrust toward cursor", 10.0, 45.0, 20.0, GRAY);

        // Fire-and-forget: renderer tells physics to do something,
        // then keeps rendering without waiting for a reply. If our handle
        // has gone stale (entity died or was recycled), the engine
        // resolves it to nothing and drops the command.
        if is_mouse_button_down(MouseButton::Left) {
            // Custom vector: thrust toward wherever the cursor is.
            if let (Some(id), Some(b)) = (controlled, latest.as_ref()) {
                if let Some(e) = b.snap.entities.iter().find(|e| e.id == id) {
                    let (mx, my) = mouse_position();
                    let dir = Vec2::new(mx, my) - e.position;
                    if dir.length_squared() > 1e-6 {
                        let _ = cmd_tx.send(Command::ApplyForce {
                            entity: id,
                            direction: dir,
                            magnitude: dir.length() * 4.0,
                            duration: 0.1,
                        });
                    }
                }
            }
        }

        if is_quit_requested() {
            break;
        }
        next_frame().await;
    }
}
