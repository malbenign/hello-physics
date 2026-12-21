//! The rendering side.
//!
//! Runs on the main thread (macroquad needs it for the window/OpenGL
//! context). Consumes `Snapshot`s from the engine, interpolates between the
//! last two, and draws. Owns everything window-related: focus, quit
//! detection, and keeping the engine's world bounds in sync with the
//! window size.

use crate::engine::{DEFAULT_DIRECTION, DEFAULT_DURATION, DEFAULT_MAGNITUDE, RADIUS, TICK};
use crate::messages::{Command, Snapshot};
use macroquad::prelude::*;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

/// A snapshot tagged with the moment it was received — the raw material
/// for interpolation.
#[derive(Clone, Copy)]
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

    loop {
        // Keep the physics world in sync with the window size.
        let (w, h) = (screen_width(), screen_height());
        if w != last_w || h != last_h {
            last_w = w;
            last_h = h;
            let _ = cmd_tx.send(Command::Viewport { width: w, height: h });
        }

        // Drain ALL pending snapshots, keeping just the last two
        while let Ok(snap) = snap_rx.try_recv() {
            if let Some(prev) = latest {
                older = Some(prev);
            }
            latest = Some(Sample {
                snap,
                at: Instant::now(),
            });
        }

        clear_background(Color::new(0.1, 0.1, 0.15, 1.0));

        if let (Some(a), Some(b)) = (older, latest) {
            // Render ONE TICK BEHIND: at "now - TICK" the state between
            // snapshots a and b is guaranteed complete, so we interpolate
            // rather than guess.
            let render_at = Instant::now() - TICK;
            let span = (b.at - a.at).as_secs_f32().max(1e-6);
            let alpha = ((render_at - a.at).as_secs_f32() / span).clamp(0.0, 1.0);

            let pos = if render_at > b.at {
                // Snapshot stalled (dropped/late): extrapolate with velocity
                b.snap.position + b.snap.velocity * (render_at - b.at).as_secs_f32()
            } else {
                a.snap.position.lerp(b.snap.position, alpha)
            };

            // Velocity vector (scaled for visibility)
            let v_tip = pos + b.snap.velocity * 0.3;
            draw_line(pos.x, pos.y, v_tip.x, v_tip.y, 2.0, GREEN);

            // Force arrow while it's active
            if b.snap.force_active {
                let f_tip = pos + b.snap.force_dir * 40.0;
                draw_line(pos.x, pos.y, f_tip.x, f_tip.y, 3.0, RED);
            }
            draw_circle(pos.x, pos.y, RADIUS, SKYBLUE);
        } else {
            draw_text("waiting for first snapshot...", 10.0, 20.0, 20.0, WHITE);
        }

        draw_text("SPACE / LEFT CLICK = thrust", 10.0, 45.0, 20.0, GRAY);

        // Fire-and-forget: renderer tells physics to do something,
        // then keeps rendering without waiting for a reply.
        if is_key_pressed(KeyCode::Space) {
            let _ = cmd_tx.send(Command::ReThrust {
                direction: DEFAULT_DIRECTION,
                magnitude: DEFAULT_MAGNITUDE,
                duration: DEFAULT_DURATION,
            });
        }
        if is_mouse_button_pressed(MouseButton::Left) {
            // Custom vector: thrust toward wherever the cursor is.
            if let Some(b) = latest {
                let (mx, my) = mouse_position();
                let dir = Vec2::new(mx, my) - b.snap.position;
                if dir.length_squared() > 1e-6 {
                    let _ = cmd_tx.send(Command::ReThrust {
                        direction: dir,
                        magnitude: DEFAULT_MAGNITUDE,
                        duration: DEFAULT_DURATION,
                    });
                }
            }
        }

        if is_quit_requested() {
            break;
        }
        next_frame().await;
    }
}
