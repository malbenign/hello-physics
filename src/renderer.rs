//! The rendering side.
//!
//! Runs on the main thread (macroquad needs it for the window/OpenGL
//! context). Consumes `Snapshot`s from the engine, interpolates between the
//! last two, and draws. Owns everything window-related: focus, quit
//! detection, keeping the engine's world bounds in sync with the window
//! size, and the snapshot history.
//!
//! Input sampling lives in [`crate::input`] — same thread (the window
//! pumps input events here), own state machine, no copy of the world: it
//! borrows the latest snapshot each frame and returns the controlled
//! handle, which this module colors by.

use crate::engine::TICK;
use crate::input::Input;
use crate::messages::{Command, Shape, Snapshot};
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

    // Input sampling owns the command-time state (token counter,
    // once-per-session flag, modifier routing) — see `crate::input`.
    let mut input = Input::new();
    // Wall-clock time of the previous frame, for the hold-to-grow timer.
    let mut prev_frame = Instant::now();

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

        // Sample input for this frame: it BORROWS the latest observation,
        // sends whatever Spawn/Update/ApplyForce commands the clicks and
        // holds produced, cycles the control anchor on TAB, and hands back
        // the controlled handle — the same handle the draw loop colors by
        // below. `frame_dt` advances the hold-to-grow timer.
        let now = Instant::now();
        let frame_dt = (now - prev_frame).as_secs_f32();
        prev_frame = now;
        let controlled =
            input.update(cmd_tx, latest.as_ref().map(|s| &s.snap), frame_dt);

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

                // Force band while it's active — drawn from the body to the
                // cursor so the line reads as the band being stretched.
                if e.force_active {
                    let (mx, my) = mouse_position();
                    let target = Vec2::new(mx, my);
                    let distance = (target - pos).length();

                    // Thin sharply as it stretches: 5.0 at rest down to 0.8 by
                    // 500px. The spread is deliberately wide and concentrated in
                    // the range the cursor actually travels, so the slack-vs-taut
                    // difference is obvious at a glance rather than a subtle drift.
                    let thickness = (5.0 - 4.2 * (distance / 500.0)).clamp(0.8, 5.0);

                    draw_line(pos.x, pos.y, target.x, target.y, thickness, RED);
                }
                // The controlled body stands out; the rest recede.
                // Control is renderer-side knowledge derived in
                // `crate::input` — the engine snapshot stays policy-free.
                let color = if Some(e.id) == controlled { SKYBLUE } else { LIGHTGRAY };
                // Draw what the engine simulated: the shape rides in the
                // snapshot, so picture and physics can't drift apart.
                match e.shape {
                    Shape::Circle { radius } => draw_circle(pos.x, pos.y, radius, color),
                    Shape::Box { half_extents } => draw_rectangle(
                        pos.x - half_extents.x,
                        pos.y - half_extents.y,
                        2.0 * half_extents.x,
                        2.0 * half_extents.y,
                        color,
                    ),
                }
            }

            // The world starts empty (no founding body): say so.
            if b.snap.entities.is_empty() {
                draw_text("the world is empty: Cmd+click for a circle, Cmd+Shift+click for a box", 10.0, 20.0, 20.0, WHITE);
            }
        } else {
            draw_text("waiting for first snapshot...", 10.0, 20.0, 20.0, WHITE);
        }

        draw_text(
            "CMD+CLICK: circle   CMD+SHIFT+CLICK: box   HOLD CMD+CLICK: grow   TAB / SHIFT+TAB: cycle   HOLD: thrust",
            10.0, 45.0, 20.0, GRAY,
        );

        // Quit: the window-close button / Cmd+Q (macroquad's own
        // detection), plus Cmd+W — the macOS "close window" convention,
        // which macroquad does not catch on its own.
        let cmd_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
        if is_quit_requested() || (cmd_held && is_key_pressed(KeyCode::W)) {
            break;
        }
        next_frame().await;
    }
}
