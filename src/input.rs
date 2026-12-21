//! The input side.
//!
//! Owns the input state machine: the spawn-token counter, the control
//! anchor (seeded from the first spawn, cycled with TAB), and the modifier
//! routing that turns raw input into `Command`s.
//!
//! It runs on the SAME thread as the renderer, and that is not an
//! oversight: macroquad (like every windowed framework) pumps input
//! events on the thread that owns the window, so there is no input to
//! read on any other thread. And input is not a stream to process
//! concurrently — it is SAMPLED once per frame, at the same instant as
//! everything else in the frame. The split worth making is modular, not
//! temporal: its own state machine, one call per frame.
//!
//! It also never owns a snapshot. The renderer owns the sample history;
//! input BORROWS the latest observation each frame, derives what it needs
//! from it, and keeps no copy — messages across threads, borrows within
//! a thread, one owner per piece of state.

use crate::messages::{Command, EntityId, EntitySnapshot, Shape, Snapshot};
use macroquad::prelude::*;
use std::sync::mpsc::Sender;

/// What a click drops into the world: Cmd+click a circle of this
/// radius, Cmd+Shift+click a box of this half-extent — both 10 px
/// across, so the world's weight balance doesn't shift with the shape.
/// This is also the STARTING size of a held spawn: holding Cmd grows
/// the body from here.
const SPAWN_RADIUS: f32 = 5.0;
const SPAWN_HALF: f32 = 5.0;

/// Hold-to-grow bounds. The largest radius a held body may reach (a box's
/// half-extent scales by the same factor, so a box caps at 8x its start).
/// Growth is eased — fast at first, slower later — so a short tap still
/// feels responsive while a long hold stays satisfying without eating the
/// screen. `GROWTH_RATE` sets how quickly the ease approaches the cap.
const MAX_RADIUS: f32 = 40.0;
const GROWTH_RATE: f32 = 3.0;

/// The frame's input state machine.
///
/// Control is no longer "the entity my Ctrl+click produced" — a fixed
/// correlation. It is a SELECTION the user animates, so three pieces of
/// state come online in order:
///
///   * `next_token` / `controlled_token` — command-time, mutated
///     SYNCHRONOUSLY when a spawn fires. The FIRST spawn request earns
///     `controlled_token`, set at send time and never cleared, because
///     observation lags a tick behind.
///   * `controlled` — the current control anchor, an `EntityId`. Seeded
///     from the token the first time that entity is observed, then MOVED
    ///     by TAB / Shift+TAB through the bodies ordered by position. It
///     is STORED, not re-derived every frame: cycling is user intent, and
///     the anchor must survive frames in which no key is pressed.
///   * Self-healing — if the anchor goes stale (its entity vanishes from
///     observations), it re-seeds from the token entity, else falls back
    ///     to the first body in order. Control never dies while bodies
///     exist.
///
/// The token is still a CORRELATION id, not an address: the engine copies
/// it back verbatim so we can tell which entity the FIRST click produced
/// (the one that becomes controlled). Commands address entities by
/// `EntityId`, minted by the engine.
pub struct Input {
    /// Unique label for the next spawn request.
    next_token: u32,
    /// The token of the FIRST spawn request — the one that becomes the
    /// controlled body. Set at send time, never cleared.
    controlled_token: Option<u32>,
    /// The current control anchor, moved by TAB / Shift+TAB. Seeded from
    /// `controlled_token` once that entity is observed.
    controlled: Option<EntityId>,
    /// A spawn request whose button is still held: the token we sent (to
    /// find the entity the engine mints for it), the shape kind, and how
    /// long the button has been down (drives the growth curve). `None`
    /// when no spawn is being grown.
    pending: Option<PendingSpawn>,
}

/// A spawn request that is still being held — the body exists (the engine
/// minted it from our `Spawn`), and we keep resizing it until release.
struct PendingSpawn {
    /// The correlation token we sent with `Spawn`, used to find the
    /// entity the engine produced (the handle arrives a tick later).
    token: u32,
    /// Circle or box; both grow by the same factor.
    is_box: bool,
    /// Seconds the button has been held, for the growth curve.
    held: f32,
}

impl Input {
    pub fn new() -> Self {
        Self {
            next_token: 0,
            controlled_token: None,
            controlled: None,
            pending: None,
        }
    }

    /// Sample this frame's input: send whatever commands the clicks and
    /// holds produced, move the control anchor on TAB, and return the
    /// controlled entity's handle.
    ///
    /// `latest` is the renderer's most recent observation, BORROWED —
    /// input never keeps it. `frame_dt` is the wall-clock seconds since
    /// the previous frame, used to advance the hold-to-grow timer.
    pub fn update(
        &mut self,
        cmd_tx: &Sender<Command>,
        latest: Option<&Snapshot>,
        frame_dt: f32,
    ) -> Option<EntityId> {
        // --- Spawn / grow --------------------------------------------------
        // Cmd+click spawns a body (any number): a circle, or a box with
        // Shift also held. The FIRST request earns the correlation token,
        // so we can tell which entity becomes the initial controlled one
        // once the engine publishes it.
        //
        // Holding Cmd keeps the body alive and GROWS it, pinned in place:
        // each frame while held we send an Update with a fresh shape AND
        // immovable=true, so the body holds its spot (and shoves other
        // bodies aside) instead of falling. Releasing sends one final
        // Update with immovable=false, dropping it back into the
        // simulation at whatever size it reached — no minimum hold, the
        // default size is the floor.
        let cmd_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
        let left_held = is_mouse_button_down(MouseButton::Left);

        if is_mouse_button_pressed(MouseButton::Left) && cmd_held {
            let (mx, my) = mouse_position();
            let shift_held = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
            let shape = if shift_held {
                Shape::Box { half_extents: Vec2::new(SPAWN_HALF, SPAWN_HALF) }
            } else {
                Shape::Circle { radius: SPAWN_RADIUS }
            };
            let _ = cmd_tx.send(Command::Spawn {
                position: Vec2::new(mx, my),
                velocity: Vec2::ZERO,
                shape,
                token: self.next_token,
            });
            if self.controlled_token.is_none() {
                self.controlled_token = Some(self.next_token);
            }
            // Track this request so we can grow it once the engine mints
            // the entity (the handle arrives a tick later, keyed by token).
            self.pending = Some(PendingSpawn {
                token: self.next_token,
                is_box: shift_held,
                held: 0.0,
            });
            self.next_token += 1;
        }

        // Grow while held: advance the hold timer, find the entity our
        // token produced, and send an Update at the eased growth size,
        // pinned in place. The body may not have appeared yet (one tick of
        // latency) — skip until it does; the Spawn already happened, so
        // nothing is lost.
        if let Some(p) = self.pending.as_mut() {
            // Locate the entity our token produced, if the engine has
            // published it yet.
            let target = latest.and_then(|s| s.entities.iter().find(|e| e.token == p.token));
            if left_held && cmd_held {
                p.held += frame_dt;
                if let Some(e) = target {
                    let growth = 1.0 - (-GROWTH_RATE * p.held).exp(); // eased 0..1
                    let scale = 1.0 + (MAX_RADIUS / SPAWN_RADIUS - 1.0) * growth;
                    let shape = if p.is_box {
                        let he = Vec2::new(SPAWN_HALF, SPAWN_HALF) * scale;
                        Shape::Box { half_extents: he }
                    } else {
                        Shape::Circle { radius: SPAWN_RADIUS * scale }
                    };
                    let _ = cmd_tx.send(Command::Update {
                        entity: e.id,
                        shape: Some(shape),
                        immovable: Some(true),
                    });
                }
            } else {
                // Released (or Cmd let go): settle at the last size and
                // hand the body back to the simulation so it falls.
                if let Some(e) = target {
                    let _ = cmd_tx.send(Command::Update {
                        entity: e.id,
                        shape: None,
                        immovable: Some(false),
                    });
                }
                self.pending = None;
            }
        }

        // --- Observe --------------------------------------------------------
        // Bodies in cycling order: left to right, top to bottom (screen y
        // grows downward, so "top" is the smaller y). Borrowed from `latest`.
        let ordered: Vec<&EntitySnapshot> = match latest {
            Some(s) => {
                let mut v: Vec<&EntitySnapshot> = s.entities.iter().collect();
                v.sort_by(|a, b| {
                    a.position
                        .x
                        .total_cmp(&b.position.x)
                        .then(a.position.y.total_cmp(&b.position.y))
                });
                v
            }
            None => Vec::new(),
        };

        // (Re)seed the anchor when it is missing or has gone stale. Prefer
        // the token entity (the first-spawned, i.e. "the" controlled one);
        // fall back to the first body in order.
        let stale = match self.controlled {
            Some(id) => !ordered.iter().any(|e| e.id == id),
            None => true,
        };
        if stale {
            let want_token = self.controlled_token;
            self.controlled = ordered
                .iter()
                .find(|e| Some(e.token) == want_token)
                .or(ordered.first())
                .map(|e| e.id);
        }

        // --- Cycle ----------------------------------------------------------
        // TAB moves the anchor forward, Shift+TAB backward, wrapping around.
        // From no anchor, forward lands on the first body, backward on
        // the last.
        if is_key_pressed(KeyCode::Tab) && !ordered.is_empty() {
            let backward = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
            let n = ordered.len();
            let here = self.controlled.and_then(|id| ordered.iter().position(|e| e.id == id));
            let next = match here {
                Some(k) if backward => (k + n - 1) % n,
                Some(k) => (k + 1) % n,
                None => {
                    if backward {
                        n - 1
                    } else {
                        0
                    }
                }
            };
            self.controlled = Some(ordered[next].id);
        }

        // --- Thrust ---------------------------------------------------------
        // Hold left click with no spawn modifier, toward the cursor.
        // Fire-and-forget: if the handle went stale, the engine drops it.
        if left_held && !cmd_held {
            let Some(id) = self.controlled else {
                return self.controlled;
            };
            if let Some(e) = ordered.iter().find(|e| e.id == id) {
                let (mx, my) = mouse_position();
                let dir = Vec2::new(mx, my) - e.position;
                let distance = dir.length();
                if distance > 1e-6 {
                    // Rubber band: a Hooke's-law term plus a cubic term that
                    // stiffens as the band stretches far, so it pulls harder
                    // the further the cursor gets.
                    //
                    // Tuned so the band can (slowly) lift the heaviest body
                    // (a 40px box, mass 64) from ~300px out: that needs a
                    // force of mass x gravity = 25,600, and these constants
                    // give ~25,800 at 300px. The margin is deliberately thin
                    // — a heavier pull just makes light bodies rocket.
                    let linear_component = distance * 5.0;
                    let cubic_component = distance.powi(3) * 0.0009;
                    let magnitude = linear_component + cubic_component;

                    let _ = cmd_tx.send(Command::ApplyForce {
                        entity: id,
                        direction: dir,
                        magnitude,
                        duration: 0.1,
                    });
                }
            }
        }

        self.controlled
    }
}