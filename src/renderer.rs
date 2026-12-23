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

/// The controls list the `h` overlay shows. One entry per gesture, key on
/// the left and what it does on the right, so the two columns line up.
const HELP_LINES: [(&str, &str); 10] = [
    ("CLICK", "control the body under the cursor"),
    ("HOLD", "thrust toward the cursor"),
    ("CMD + CLICK", "spawn a circle (hold to grow it)"),
    ("CMD + SHIFT + CLICK", "spawn a box"),
    ("CMD + F", "rain random bodies (toggle)"),
    ("SHIFT + CLICK", "despawn the body under the cursor"),
    ("CMD + T", "detonate: the body goes, everything else flies"),
    ("CMD + R", "clear the world (asks first)"),
    ("H", "show or hide this help"),
    ("CMD + W", "quit"),
];

/// Draw the help overlay: a dimmed veil, a title, the controls list, and
/// the key that dismisses it.
///
/// Sized from what the font actually reserves — `measure_text` first, then
/// lay out from the measured heights — so the panel fits at any window size
/// and no line is clipped. The veil is drawn over the world so the overlay
/// reads as a panel rather than as text spilled on top of the simulation.
fn draw_help() {
    draw_rectangle(0.0, 0.0, screen_width(), screen_height(), Color::new(0.0, 0.0, 0.0, 0.72));

    let title = "Controls";
    let dismiss = "press H or ESC to close";
    let title_size = 28.0;
    let size = 20.0;

    let title_dims = measure_text(title, None, title_size as u16, 1.0);
    let dismiss_dims = measure_text(dismiss, None, size as u16, 1.0);

    // Measure the widest key and the widest description, so the two columns
    // can be centred as a block without measuring every line twice.
    let mut key_w: f32 = 0.0;
    let mut desc_w: f32 = 0.0;
    let mut line_step: f32 = 0.0;
    for (key, desc) in HELP_LINES {
        let kd = measure_text(key, None, size as u16, 1.0);
        let dd = measure_text(desc, None, size as u16, 1.0);
        key_w = key_w.max(kd.width);
        desc_w = desc_w.max(dd.width);
        line_step = line_step.max(kd.height.max(dd.height));
    }

    let pad_x = 28.0;
    let pad_y = 24.0;
    let key_gap = 20.0;
    let title_gap = 18.0;
    let dismiss_gap = 22.0;

    // The table is key column + gutter + description column.
    let table_w = key_w + key_gap + desc_w;
    let text_w = table_w.max(title_dims.width).max(dismiss_dims.width);
    let box_w = text_w + 2.0 * pad_x;
    // Baselines stack: title, then one line per gesture, then the dismiss
    // hint. Each line occupies its own measured height.
    let box_h = title_dims.height
        + title_gap
        + line_step * HELP_LINES.len() as f32
        + dismiss_gap
        + dismiss_dims.height
        + 2.0 * pad_y;

    // Clamp the box into the window: on a short window the panel would
    // otherwise run off both edges.
    let bx = ((screen_width() - box_w) / 2.0).max(0.0);
    let by = ((screen_height() - box_h) / 2.0).max(0.0);

    draw_rectangle(bx, by, box_w, box_h, Color::new(0.13, 0.13, 0.18, 1.0));
    draw_rectangle_lines(bx, by, box_w, box_h, 2.0, SKYBLUE);

    // Centre the table inside the panel, so the key column sits where the
    // widest line's key column would.
    let table_x = bx + (box_w - table_w) / 2.0;
    let title_x = bx + (box_w - title_dims.width) / 2.0;
    let dismiss_x = bx + (box_w - dismiss_dims.width) / 2.0;

    // `draw_text` takes a BASELINE, and `offset_y` is the ascent above it,
    // so the first baseline is pad_y below the top plus its own ascent.
    let mut baseline = by + pad_y + title_dims.offset_y;
    draw_text(title, title_x, baseline, title_size, WHITE);

    baseline += title_gap + line_step;
    for (i, (key, desc)) in HELP_LINES.iter().enumerate() {
        let y = baseline + i as f32 * line_step;
        draw_text(key, table_x, y, size, SKYBLUE);
        draw_text(desc, table_x + key_w + key_gap, y, size, LIGHTGRAY);
    }

    draw_text(dismiss, dismiss_x, baseline + (HELP_LINES.len() as f32 - 1.0) * line_step + dismiss_gap, size, GRAY);
}

/// Draw the Cmd+R confirmation: a dimmed veil over the world, a panel with
/// the question, and the two answers.
///
/// The veil is drawn OVER everything (this is the last thing the frame
/// does) so the prompt reads as modal — the world behind it is still
/// visible, because "what am I about to lose?" is the question being
/// asked, but nothing behind it can be clicked.
fn draw_clear_prompt(count: u32) {
    // Dim the world without hiding it.
    draw_rectangle(0.0, 0.0, screen_width(), screen_height(), Color::new(0.0, 0.0, 0.0, 0.55));

    let question = format!("Clear the world? This destroys {} {}.", count, if count == 1 { "body" } else { "bodies" });
    let answers = "Y: clear   N / ESC: keep";

    let size = 24.0;
    // `draw_text` takes a BASELINE, and `offset_y` is the ascent above it,
    // so a line occupies `offset_y` above its y and `height - offset_y`
    // below. Measuring first means the panel is sized from what the font
    // actually reserves rather than from the nominal font size, and the
    // text lands inside the box at any window size.
    let question_dims = measure_text(&question, None, size as u16, 1.0);
    let answers_dims = measure_text(answers, None, size as u16, 1.0);

    let pad_x = 24.0;
    let pad_y = 20.0;
    let gap = 14.0;
    let text_w = question_dims.width.max(answers_dims.width);
    // Baseline-to-baseline is the tallest line's height, plus the gap.
    let line_step = question_dims.height.max(answers_dims.height);
    let box_w = text_w + 2.0 * pad_x;
    let box_h = line_step + gap + 2.0 * pad_y;

    let cx = screen_width() / 2.0;
    let cy = screen_height() / 2.0;
    let bx = cx - box_w / 2.0;
    let by = cy - box_h / 2.0;

    draw_rectangle(bx, by, box_w, box_h, Color::new(0.13, 0.13, 0.18, 1.0));
    draw_rectangle_lines(bx, by, box_w, box_h, 2.0, SKYBLUE);

    // First line's baseline sits pad_y below the top, plus its own ascent.
    let first_baseline = by + pad_y + question_dims.offset_y;
    draw_text(&question, cx - question_dims.width / 2.0, first_baseline, size, WHITE);
    let second_baseline = first_baseline + line_step + gap;
    draw_text(answers, cx - answers_dims.width / 2.0, second_baseline, size, GRAY);
}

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
        // Keep the physics world in sync with the window size — but NOT
        // while the clear prompt is up: the world is frozen mid-question,
        // and a resize is not a consent to change it.
        let (w, h) = (screen_width(), screen_height());
        if !input.confirming() && (w != last_w || h != last_h) {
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
        // holds produced, and hands back the controlled handle — the same
        // handle the draw loop colors by below. `frame_dt` advances the
        // hold-to-grow timer.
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

            // The world starts empty (no founding body): say so, and point
            // at the help rather than spelling out every gesture here.
            if b.snap.entities.is_empty() {
                draw_text("the world is empty — press 'h' for help", 10.0, 20.0, 20.0, WHITE);
            }
        } else {
            draw_text("waiting for first snapshot...", 10.0, 20.0, 20.0, WHITE);
        }

        // One short line, always: the full list lives behind 'h'. A hint bar
        // long enough to be complete ran off the edge of the default window,
        // and a controls list nobody can read is worse than none.
        draw_text("press 'h' for help", 10.0, 45.0, 20.0, GRAY);

        // Quit: the window-close button / Cmd+Q (macroquad's own
        // detection), plus Cmd+W — the macOS "close window" convention,
        // which macroquad does not catch on its own.
        //
        // Suppressed while the clear prompt is up: Cmd+R is a question
        // now, and the window must not close in the middle of answering
        // it. Cmd+W stays live — closing the window is a decision the
        // user can always make.
        let cmd_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
        if !input.confirming() && (is_quit_requested() || (cmd_held && is_key_pressed(KeyCode::W))) {
            break;
        }

        // The help overlay. Drawn over the world like the clear prompt, but
        // it does NOT suspend input — help is meant to be readable mid-play,
        // and the world keeps simulating behind it.
        if input.help_open() {
            draw_help();
        }

        // The clear confirmation. Drawn LAST so it sits over the world it
        // is about to destroy, and while it is up the rest of input is
        // suspended (see `crate::input`) — the prompt is the only thing
        // the frame can do.
        if let Some(count) = input.pending_clear_count() {
            draw_clear_prompt(count);
        }

        next_frame().await;
    }
}
