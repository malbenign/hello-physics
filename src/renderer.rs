//! The rendering side.
//!
//! Runs on the main thread (macroquad needs it for the window/OpenGL
//! context). Consumes `Snapshot`s from the engine, interpolates between the
//! last two, and draws. Owns everything window-related: focus, quit
//! detection, keeping the engine's world bounds in sync with the window
//! size, and the snapshot history.
//!
//! Input sampling lives in [`crate::controller`] — same thread (the window
//! pumps input events here), own state machine, no copy of the world: it
//! borrows the latest snapshot each frame and returns the controlled
//! handle, which this module colors by.

use crate::engine::TICK;
use crate::controller::{FUSE_DARK, FUSE_FLASHES, FUSE_LIT, FUSE_TOTAL, Input};
use crate::messages::{Command, EntityId, Shape, Snapshot};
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
    ("CMD + T", "detonate the controlled body, then control a random one"),
    ("CMD + R", "clear the world (asks first)"),
    ("H", "show or hide this help"),
    ("CMD + W", "quit"),
];

/// The flash the renderer draws on a body whose fuse is burning.
///
/// Takes the fuse's progress (`0.0..=1.0`, handed over by `crate::controller`)
/// and returns whether the body is LIT. The rhythm lives in
/// [`crate::controller::FUSE_FLASHES`]; this only walks it, so the timing table
/// exists in exactly one place.
///
/// Each flash is a lit half followed by a dark half, and the split is fixed
/// rather than eased: a body that snaps between two colours reads as
/// blinking, while one that fades reads as breathing. A fuse should blink.
pub fn fuse_lit(progress: f32) -> bool {
    let elapsed = progress.clamp(0.0, 1.0) * FUSE_TOTAL;

    // Walk the rhythm table until the elapsed time lands inside one flash.
    // Its first half is lit, its second dark.
    let mut start = 0.0;
    for dur in FUSE_FLASHES {
        if elapsed < start + dur {
            return (elapsed - start) < dur * 0.5;
        }
        start += dur;
    }
    false
}

/// The grey ramp an uncontrolled body's shade is drawn from.
///
/// Two anchors rather than a fixed palette, so the ramp is continuous instead
/// of a list a body's slot index would step through visibly. `SHADE_LIGHT` is
/// the bright end — where the old flat grey sat — and `SHADE_DARK` the dim
/// end. Neither is near the background, which is what keeps an uncontrolled
/// body readable while the controlled one still stands out.
const SHADE_LIGHT: f32 = 0.82;
const SHADE_DARK: f32 = 0.34;

/// The shade of grey an uncontrolled body is drawn in.
///
/// Derived from the body's handle rather than drawn from a random stream, and
/// that is the whole design. A shade has to be STABLE: redrawn at random each
/// frame, a body would strobe, and a body whose shade drifted with the frame
/// count would read as a different body. Hashing the handle gives a value
/// that differs per body and stays put for as long as that body lives, with
/// no cache, no lookup table, and nothing for the draw loop to keep in sync.
///
/// The handle is hashed rather than used directly because slot indices are
/// handed out densely — `index` alone would walk the ramp in order, so the
/// first few bodies would land on nearly the same shade and the variety would
/// only arrive much later. A hash spreads a dense run across the whole range,
/// which is the point of having several shades at all.
///
/// Appearance is the renderer's own vocabulary: the snapshot carries shape and
/// motion, never colour, so nothing crosses the boundary to support this.
///
/// The mixing is its own rather than `RandomState`, and that is a correction
/// worth recording. The obvious implementation reached for
/// `RandomState::new().build_hasher()` — the same source `crate::controller::Random`
/// uses for the fill's positions — and that is WRONG here. `RandomState` keys
/// are random PER INSTANCE, so every call got a different key and the same
/// body came back a different shade each time it was drawn. That is fine for
/// positions, which are meant to vary, and fatal for a shade, which must not.
/// A value that has to be stable needs a hash with no secret in it.
fn grey_shade(id: EntityId) -> Color {
    // FNV-1a: a fixed mixing function, no seed, no state. Deterministic by
    // construction, so a body's shade is the same on every frame and in every
    // process — which is the property that makes it read as the body's own
    // colour rather than as noise.
    const PRIME: u32 = 0x0100_0193;
    let mut h: u32 = 0x811C_9DC5;
    for word in [id.index, id.generation] {
        h ^= word;
        h = h.wrapping_mul(PRIME);
    }
    // More mixing before the narrow-down: the last multiplication leaves the
    // low bits better distributed than the high ones for this input shape, and
    // a second round keeps both halves of the ramp populated.
    h ^= h >> 15;
    h = h.wrapping_mul(PRIME);
    h ^= h >> 13;

    // Normalise to `0.0..=1.0`.
    let t = (h as f32) / (u32::MAX as f32);
    let level = SHADE_DARK + (SHADE_LIGHT - SHADE_DARK) * t;
    Color::new(level, level, level, 1.0)
}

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
    // once-per-session flag, modifier routing) — see `crate::controller`.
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
        // sends whatever Spawn/Update/AttachBand commands the clicks and
        // holds produced, and hands back the controlled handle — the same
        // handle the draw loop colors by below. `frame_dt` advances the
        // hold-to-grow timer.
        let now = Instant::now();
        let frame_dt = (now - prev_frame).as_secs_f32();
        prev_frame = now;
        let controlled =
            input.update(cmd_tx, latest.as_ref().map(|s| &s.snap), frame_dt);

        // Freeze the world while a modal overlay is up. AFTER `update`, so
        // the level reflects the overlays this frame just opened or closed —
        // and outside it, because `update` returns early while the clear
        // prompt is up and the transition out of a pause must still run.
        input.sync_pause(cmd_tx);

        clear_background(Color::new(0.1, 0.1, 0.15, 1.0));

        if let Some(b) = latest.as_ref() {
            // Render ONE TICK BEHIND: at "now - TICK" the state between
            // snapshots is guaranteed complete, so we interpolate rather
            // than guess.
            let render_at = Instant::now() - TICK;
            let stalled = render_at > b.at;

            // Where each entity will be DRAWN, hoisted out of the draw
            // loop so the bands below can resolve their endpoints through
            // the SAME interpolation — a band drawn from raw snapshot
            // positions would sit a tick behind the bodies it connects.
            // Interpolate against the SAME handle in the older snapshot,
            // matched by id, never by list position, because the engine
            // may recycle slots. The lists are short, so the lookups stay
            // linear like everything else here.
            let drawn: Vec<(EntityId, Vec2)> = b
                .snap
                .entities
                .iter()
                .map(|e| {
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
                    (e.id, pos)
                })
                .collect();

            // Bands, drawn from the snapshot's OWN band list: the line ends
            // where the engine says the band is attached — at the dragged
            // anchor, never at the live cursor. The anchor is a marker: no
            // shape is drawn for it, so the line ends at the point where the
            // cursor stands, one tick behind. A band whose endpoint is
            // missing from the map is skipped — a transient race only, since
            // the engine retires a band when an endpoint dies.
            for band in &b.snap.bands {
                let pa = drawn
                    .iter()
                    .find(|(id, _)| *id == band.a.entity)
                    .map(|(_, pos)| *pos + band.a.offset);
                let pb = drawn
                    .iter()
                    .find(|(id, _)| *id == band.b.entity)
                    .map(|(_, pos)| *pos + band.b.offset);
                if let (Some(pa), Some(pb)) = (pa, pb) {
                    let distance = (pb - pa).length();

                    // Thin sharply as it stretches: 5.0 at rest down to 0.8 by
                    // 500px, measured between the band's own endpoints. The
                    // spread is deliberately wide and concentrated in the range
                    // the cursor actually travels, so the slack-vs-taut
                    // difference is obvious at a glance rather than a subtle
                    // drift.
                    let thickness = (5.0 - 4.2 * (distance / 500.0)).clamp(0.8, 5.0);

                    draw_line(pa.x, pa.y, pb.x, pb.y, thickness, RED);
                }
            }

            for (e, &(_, pos)) in b.snap.entities.iter().zip(&drawn) {
                // A marker body is drawn as NOTHING: it is a point the app
                // stands in for (the band anchor), not a body. It stays in
                // the `drawn` map above so bands still resolve their
                // endpoints through it — the line ends at the marker's
                // position even though no shape is drawn there.
                if e.marker {
                    continue;
                }

                // The controlled body stands out; the rest recede into a spread
                // of greys, each body keeping its own shade for as long as it
                // lives. Control is renderer-side knowledge derived in
                // `crate::controller` — the engine snapshot stays policy-free.
                let mut color = if Some(e.id) == controlled {
                    SKYBLUE
                } else {
                    grey_shade(e.id)
                };

                // A body whose fuse is burning flashes red instead, over its
                // control colour. The progress comes from input, which owns
                // the timer; the engine never sees a fuse.
                //
                // Several bodies can be alight at once — arming does not block
                // arming — and each keeps its OWN clock, so they flash out of
                // step rather than in unison. Collecting the progress once per
                // entity here would be an O(n·m) scan per frame; the list is
                // short enough that the simple lookup is fine.
                let progress = input.pending_blasts().find(|(id, _)| *id == e.id);
                if let Some((_, progress)) = progress {
                    color = if fuse_lit(progress) { FUSE_LIT } else { FUSE_DARK };
                }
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

            // NOTE: the "the world is empty" notice used to live here, sharing
            // this slot with the help hint below. It is gone: the hint says
            // what to do, and an empty world needs no further explanation.
        } else {
            draw_text("waiting for first snapshot...", 10.0, 20.0, 20.0, WHITE);
        }

        // One short line, always: the full list lives behind 'h'. A hint bar
        // long enough to be complete ran off the edge of the default window,
        // and a controls list nobody can read is worse than none.
        //
        // At y=20, the top-left slot the empty-world notice used to hold.
        draw_text("press 'h' for help", 10.0, 20.0, 20.0, GRAY);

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

        // The help overlay. Drawn over the world like the clear prompt, and
        // it now suspends the world too — see `crate::controller::wants_pause`.
        // Opening it mid-play used to let the world run on behind the panel,
        // so the bodies you were reading about had moved by the time you
        // closed it.
        if input.help_open() {
            draw_help();
        }

        // The clear confirmation. Drawn LAST so it sits over the world it
        // is about to destroy, and while it is up the rest of input is
        // suspended (see `crate::controller`) — the prompt is the only thing
        // the frame can do.
        if let Some(count) = input.pending_clear_count() {
            draw_clear_prompt(count);
        }

        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Elapsed time at which flash `i` begins, summed from the rhythm table.
    fn start_of(i: usize) -> f32 {
        FUSE_FLASHES[..i].iter().sum()
    }

    #[test]
    fn the_rhythm_is_two_slow_flashes_then_three_quick_ones() {
        // The shape the request asked for, asserted directly rather than by
        // eye. Two entries at least three times the length of the last three.
        assert_eq!(FUSE_FLASHES.len(), 5, "two slow plus three quick");
        for &slow in &FUSE_FLASHES[..2] {
            for &quick in &FUSE_FLASHES[2..] {
                assert!(
                    slow > quick * 3.0,
                    "slow flash {slow} is not clearly slower than quick {quick}"
                );
            }
        }
        // Slow ones come first, so the charge-up eases into the blast rather
        // than starting frantic and calming down. Checked pairwise across the
        // split rather than as one literal comparison.
        let split = FUSE_FLASHES.len() / 2 + 1;
        for (a, b) in FUSE_FLASHES[..split].iter().zip(FUSE_FLASHES[split..].iter()) {
            assert!(a >= b, "the rhythm does not start slow: {FUSE_FLASHES:?}");
        }
    }

    #[test]
    fn the_fuse_blinks_rather_than_fading() {
        // Sample the middle of each flash's halves. Every flash must light up
        // AND go dark, or it is not a blink — a body that lit for the whole
        // fuse would just look red.
        for (i, &dur) in FUSE_FLASHES.iter().enumerate() {
            let start = start_of(i);
            let half = dur * 0.5;
            let lit_at = (start + half * 0.5) / FUSE_TOTAL;
            let dark_at = (start + half + half * 0.5) / FUSE_TOTAL;
            assert!(fuse_lit(lit_at), "flash {i} never lights up");
            assert!(!fuse_lit(dark_at), "flash {i} never goes dark");
        }
    }

    #[test]
    fn the_fuse_starts_lit_and_ends_dark() {
        // Opening lit tells the user the keypress registered; ending dark is
        // what makes the final flash read as the last beat before the blast.
        assert!(fuse_lit(0.0), "the fuse must open lit");
        assert!(!fuse_lit(1.0), "the fuse must end dark");
    }

    #[test]
    fn the_blast_follows_the_last_flash_not_the_fuse_total() {
        // The blast is fired when the timer passes FUSE_TOTAL, which is the
        // point the rhythm table runs out. If the two disagreed, the last
        // flash would be cut short or the body would sit lit after detonating.
        let summed: f32 = FUSE_FLASHES.iter().sum();
        assert!(
            (summed - FUSE_TOTAL).abs() < 1e-6,
            "rhythm sums to {summed} but FUSE_TOTAL is {FUSE_TOTAL}"
        );
    }

    #[test]
    fn progress_outside_the_unit_range_is_clamped() {
        // A frame with a huge dt, or a timer that overshot, must not panic or
        // read as some unrelated flash. Both ends behave like the ends.
        assert!(fuse_lit(-1.0), "negative progress clamps to the open");
        assert!(!fuse_lit(5.0), "overshoot clamps to the end");
    }

    #[test]
    fn every_flash_boundary_is_walked_exactly_once() {
        // Marching elapsed time forward must produce the lit/dark alternation
        // in order — five rises and five falls, no flash skipped and none
        // doubled. This is what catches an off-by-one in the table walk.
        let steps = 4000usize;
        let mut rises = 0usize;
        let mut falls = 0usize;
        // Seeded UNLIT rather than from the first sample, because the fuse
        // opens lit: starting the walk inside a lit half would miss that
        // flash's rise and report one fewer.
        let mut was = false;
        for i in 0..=steps {
            let now = fuse_lit(i as f32 / steps as f32);
            if now && !was {
                rises += 1;
            }
            if !now && was {
                falls += 1;
            }
            was = now;
        }
        assert_eq!(rises, FUSE_FLASHES.len(), "expected one rise per flash");
        // Falls match rises rather than trailing by one: each flash ends in
        // its own dark half, so the last one falls too. The fuse closing dark
        // is what makes the final flash read as the beat before the blast.
        assert_eq!(falls, FUSE_FLASHES.len(), "expected a fall per flash");
    }

    // --- Body shades ------------------------------------------------------
    //
    // Uncontrolled bodies are drawn in a spread of greys, each derived from
    // the body's handle. Two properties have to hold for that to read as
    // "bodies" rather than "flicker", and both are testable without a window
    // because `grey_shade` is a pure function of its input.

    const A: EntityId = EntityId { index: 0, generation: 0 };
    const B: EntityId = EntityId { index: 1, generation: 0 };
    const C: EntityId = EntityId { index: 2, generation: 0 };

    /// The grey level of a colour — its red channel, which is the level.
    fn level(c: Color) -> f32 {
        c.r
    }

    #[test]
    fn a_shade_is_stable_for_a_given_body() {
        // The property that matters most: the same body must not change colour
        // between frames. A shade redrawn per frame would make the world
        // strobe, and a body whose shade drifted would read as a different
        // body. Nothing is cached, so stability comes entirely from the input
        // being fixed — which is what this pins down.
        for _ in 0..100 {
            assert_eq!(level(grey_shade(B)), level(grey_shade(B)));
        }
    }

    #[test]
    fn bodies_get_different_shades_not_one_flat_grey() {
        // The whole point of the change: three bodies should not all be the
        // same grey. Hashing rather than using the raw index is what buys this
        // — a dense run of indices has to land spread across the ramp.
        let shades: Vec<f32> = [A, B, C].iter().map(|id| level(grey_shade(*id))).collect();
        // Counted by sorting rather than hashing: `f32` is neither `Eq` nor
        // `Hash`, and a float equality check would be the wrong tool anyway.
        let mut sorted = shades.clone();
        sorted.sort_by(f32::total_cmp);
        let distinct = sorted.windows(2).filter(|w| w[0] != w[1]).count() + 1;
        assert!(
            distinct > 1,
            "the shades must differ between bodies, got {shades:?}"
        );
    }

    #[test]
    fn shades_stay_inside_the_grey_ramp() {
        // Every body must stay readable and must not collide with the
        // background or with the controlled body's blue. A shade outside the
        // ramp would either vanish into `clear_background` or shout.
        for index in 0..200u32 {
            let id = EntityId { index, generation: index % 4 };
            let l = level(grey_shade(id));
            assert!(
                (SHADE_DARK..=SHADE_LIGHT).contains(&l),
                "{id:?} shaded outside the ramp: {l}"
            );
        }
    }

    #[test]
    fn shades_are_really_grey() {
        // One channel, equal in all three: a tinted "grey" would read as a
        // different body kind rather than as the same kind at another shade.
        for index in 0..50u32 {
            let c = grey_shade(EntityId { index, generation: 0 });
            assert_eq!(c.r, c.g);
            assert_eq!(c.g, c.b);
            assert_eq!(c.a, 1.0);
        }
    }

    #[test]
    fn a_recycled_slot_gets_a_different_shade() {
        // Slots are reused with a bumped generation, so a successor is a
        // different body as far as the renderer is concerned — and a different
        // shade is the visible confirmation that it is. Hashing the generation
        // is what makes this hold; index alone would repeat the old body's
        // shade on its successor.
        let old = EntityId { index: 5, generation: 0 };
        let successor = EntityId { index: 5, generation: 1 };
        assert_ne!(
            level(grey_shade(old)),
            level(grey_shade(successor)),
            "a recycled slot should not keep its predecessor's shade"
        );
    }

    #[test]
    fn the_ramp_spreads_across_a_dense_run_of_slots() {
        // A dense run of indices is what the arena actually hands out, and the
        // reason for hashing rather than using the index directly: without the
        // hash, consecutive bodies would land on nearly the same shade and the
        // variety would only arrive much later.
        let levels: Vec<f32> = (0..40u32)
            .map(|i| level(grey_shade(EntityId { index: i, generation: 0 })))
            .collect();
        let span = levels.iter().fold(f32::MIN, |a, b| a.max(*b))
            - levels.iter().fold(f32::MAX, |a, b| a.min(*b));
        let ramp = SHADE_LIGHT - SHADE_DARK;
        assert!(
            span > ramp * 0.5,
            "consecutive slots should spread across more than half the ramp, got span {span} of {ramp}"
        );
    }
}

