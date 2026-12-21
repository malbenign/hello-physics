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
const SPAWN_RADIUS: f32 = 5.0;
const SPAWN_HALF: f32 = 5.0;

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
}

impl Input {
    pub fn new() -> Self {
        Self {
            next_token: 0,
            controlled_token: None,
            controlled: None,
        }
    }

    /// Sample this frame's input: send whatever commands the clicks and
    /// holds produced, move the control anchor on TAB, and return the
    /// controlled entity's handle.
    ///
    /// `latest` is the renderer's most recent observation, BORROWED —
    /// input never keeps it.
    pub fn update(
        &mut self,
        cmd_tx: &Sender<Command>,
        latest: Option<&Snapshot>,
    ) -> Option<EntityId> {
        // --- Spawn ----------------------------------------------------------
        // Cmd+click spawns a body (any number): a circle, or a box with
        // Shift also held. The FIRST request earns the correlation token,
        // so we can tell which entity becomes the initial controlled one
        // once the engine publishes it.
        if is_mouse_button_pressed(MouseButton::Left) {
            let cmd_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
            if cmd_held {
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
                self.next_token += 1;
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
        let super_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
        if is_mouse_button_down(MouseButton::Left) && !super_held {
            if let Some(id) = self.controlled {
                if let Some(e) = ordered.iter().find(|e| e.id == id) {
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

        self.controlled
    }
}