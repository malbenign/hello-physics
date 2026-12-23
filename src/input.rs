//! The input side.
//!
//! Owns the input state machine: the spawn-token counter, the control
//! anchor (aimed by click), the despawn gesture, and the modifier routing
//! that turns raw input into `Command`s.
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
//!
//! A plain left click is an AIM, not a thrust: it picks the body under the
//! cursor as the control anchor (the anchor itself stays stored state,
//! since aiming is user intent that has to outlive the frame).
//!
//! Cmd+click spawns a circle, Cmd+Shift+click a box, Shift+click retires the
//! body under the cursor, Cmd+T detonates the controlled one — it is destroyed
//! by its own blast, which throws every other body away from where it stood —
//! and Cmd+R asks Y/N before clearing the world, since the prompt is
//! renderer-side confirmation and no `Clear` command is sent until the user
//! says so. `h` toggles the help overlay.

use crate::messages::{Command, EntityId, EntitySnapshot, Shape, Snapshot};
use macroquad::prelude::*;
use std::sync::mpsc::Sender;

/// What a click drops into the world: Cmd+click a circle of this radius,
/// Cmd+Shift+click a box of this half-extent — both 10 px across, so the
/// world's weight balance doesn't shift with the shape. This is also the
/// STARTING size of a held spawn: holding Cmd grows the body from here.
const SPAWN_RADIUS: f32 = 5.0;
const SPAWN_HALF: f32 = 5.0;

/// Hold-to-grow bounds. The largest radius a held body may reach —
/// about twice its current cap's area (√2 × 40 ≈ 56.6), so a held body
/// grows to roughly 4× the linear cap it used to have. Growth is eased —
/// fast at first, slower later — so a short tap still feels responsive
/// while a long hold stays satisfying without eating the screen.
/// `GROWTH_RATE` sets how quickly the ease approaches the cap; lower is
/// slower.
const MAX_RADIUS: f32 = 56.57;
const GROWTH_RATE: f32 = 2.1;

/// Natural length of the rubber band in pixels. Below this distance
/// the band is slack and produces no pull; above it, tension grows
/// linearly (plus a cubic stiffening term) with the stretch past the
/// rest length.
const REST_LENGTH: f32 = 20.0;

/// How close a click may be to a body and still count as hitting it, in
/// pixels. Bodies are only ~10 px across, so exact containment makes them
/// fiddly to click; a small halo means a near-miss still selects (or
/// retires) the body you were pointing at. It does not stack between
/// overlapping bodies — the topmost hit wins.
const PICK_TOLERANCE: f32 = 6.0;

/// Impulse strength of a detonation, in the same units `Command::Radial`
/// takes. A body's kick is this divided by its distance from the blast and
/// by its own mass, so what this buys a spawn-sized body (mass ~0.79) is
/// ~10000 px/s at 10 px, ~5000 at 100 px, ~1300 at 400 px — a close blast
/// leaves the window immediately and a distant one still clears the screen.
///
/// This is the APP's constant rather than the engine's: the field is a
/// primitive with no opinion about how strong a bomb is, so the strength
/// belongs with the gesture that fires it.
const BLAST_STRENGTH: f32 = 8.0e5;

/// How far a shape's footprint reaches from its center, as a single
/// radius. Circles are exact; a box uses its circumradius (corner), which
/// over-reaches on the axes but keeps the pick one uniform, shape-agnostic
/// comparison — a box's corners are the parts a click most often means to
/// hit, and the engine draws what it simulated, so this matches the
/// picture without pretending to be an exact box test.
fn pick_reach(shape: Shape) -> f32 {
    match shape {
        Shape::Circle { radius } => radius,
        Shape::Box { half_extents } => half_extents.length(),
    }
}

/// The frame's input state machine.
///
/// Control is a SELECTION the user animates, so three pieces of state come
/// online in order:
///
///   * `next_token` / `controlled_token` — command-time, mutated
///     SYNCHRONOUSLY when a spawn fires. The FIRST spawn request earns
///     `controlled_token`, set at send time and never cleared, because
///     observation lags a tick behind.
///   * `controlled` — the current control anchor, an `EntityId`. Seeded
///     from the token the first time that entity is observed, then MOVED
///     by AIMING (a plain click picks the body under the cursor). It is
///     STORED, not re-derived every frame: aiming is user intent, and the
///     anchor must survive frames in which no key is pressed.
///   * Self-healing — if the anchor goes stale (its entity vanishes from
///     observations, e.g. it was Shift+clicked away or the world was
///     cleared), it re-seeds from the token entity, else falls back to the
///     first body in order. Control never dies while bodies exist.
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
    /// The current control anchor, aimed by click. Seeded from
    /// `controlled_token` once that entity is observed.
    controlled: Option<EntityId>,
    /// A spawn request whose button is still held: the token we sent (to
    /// find the entity the engine mints for it), the shape kind, and how
    /// long the button has been down (drives the growth curve). `None`
    /// when no spawn is being grown.
    pending: Option<PendingSpawn>,
    /// Cmd+R has been pressed and the world has not been cleared yet:
    /// `None` when nothing is pending, else the number of bodies the
    /// prompt is about to destroy. The count is observation, the answer
    /// is input, and the renderer is the one that draws the prompt — so
    /// the count rides here, borrowed alongside the snapshot, and this
    /// module stays the only one that may act on the prompt.
    clear_prompt: Option<u32>,
    /// Whether the help overlay is showing, toggled by `h`. The KEY is
    /// owned here, because input is the one place that samples keys and
    /// decides what they mean; the renderer only draws what it is told.
    /// Like the clear prompt this is UI state rather than simulation
    /// state — the engine never hears about it.
    help_open: bool,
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
            clear_prompt: None,
            help_open: false,
        }
    }

    /// How many bodies a pending Cmd+R prompt is about to destroy — the
    /// renderer draws the prompt around this number. `None` means nothing
    /// is pending. Read-only: only `update` may RESOLVE the prompt, and
    /// only by sending `Command::Clear`.
    pub fn pending_clear_count(&self) -> Option<u32> {
        self.clear_prompt
    }

    /// Whether a confirmation prompt is up. While it is, the rest of input
    /// is suspended (no spawn, no aim, no thrust) so the click that
    /// dismisses it can't also do something to the world — the renderer
    /// reads this to skip the help overlay and the quit keys.
    pub fn confirming(&self) -> bool {
        self.clear_prompt.is_some()
    }

    /// Whether the help overlay is showing, for the renderer to draw.
    /// Read-only: `update` owns the `h` key and is the only thing that
    /// changes it.
    pub fn help_open(&self) -> bool {
        self.help_open
    }

    /// The body under a point, or `None`. "Under" means inside the shape's
    /// footprint, or within [`PICK_TOLERANCE`] of it — small bodies need
    /// the halo to be clickable. When several bodies overlap the point, the
    /// one the cursor is DEEPEST inside wins, with its position as the
    /// tie-break, so the pick is a stable function of the picture rather
    /// than of arena order: overlapping bodies read as "the one I'm most
    /// clearly inside of".
    fn pick(entities: &[&EntitySnapshot], x: f32, y: f32) -> Option<EntityId> {
        let point = Vec2::new(x, y);
        let mut best: Option<(f32, Vec2, EntityId)> = None;
        for e in entities {
            // Signed distance to the body's footprint: <= 0 means inside,
            // so a hit is any body within the tolerance band.
            let d = (point - e.position).length() - pick_reach(e.shape);
            let hit = d <= PICK_TOLERANCE;
            let better = match best {
                // Deepest inside wins; equal distance falls back to
                // position so the choice never depends on slot order.
                // Components are compared with total_cmp, since Vec2 has no
                // total order of its own.
                Some((bd, bp, _)) => {
                    d < bd || (d == bd
                        && e.position.x.total_cmp(&bp.x).then(e.position.y.total_cmp(&bp.y)).is_lt())
                }
                None => true,
            };
            if hit && better {
                best = Some((d, e.position, e.id));
            }
        }
        best.map(|(_, _, id)| id)
    }

    /// Sample this frame's input: send whatever commands the clicks and
    /// holds produced, and return the controlled entity's handle.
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
        // --- Observe --------------------------------------------------------
        // Bodies in a fixed order: left to right, top to bottom (screen y
        // grows downward, so "top" is the smaller y). Borrowed from
        // `latest`. Computed FIRST because every gesture below — aim,
        // despawn, clear — is addressed at what is currently on screen, and
        // the ordering is what the reseed falls back to when it has to pick
        // an anchor on its own.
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

        // --- Clear confirmation ---------------------------------------------
        // Cmd+R ASKS before it clears: it is destructive, and one
        // mis-keystroke should not empty the world. Y clears, N or Escape
        // backs out; anything else is ignored.
        //
        // This runs BEFORE the rest of input and the rest RETURNS while
        // the prompt is up, so the world is frozen mid-question: no spawn,
        // no aim, no thrust — the click that answers must not also do
        // something to the world.
        let cmd_held = is_key_down(KeyCode::LeftSuper) || is_key_down(KeyCode::RightSuper);
        let left_held = is_mouse_button_down(MouseButton::Left);
        let shift_held = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);

        if self.clear_prompt.is_none() && cmd_held && is_key_pressed(KeyCode::R) {
            // Freeze whatever hold is in flight BEFORE the prompt takes
            // over: the mouse may still be down when Cmd+R lands, and a
            // pending spawn must be settled rather than grown by a timer
            // nobody is watching anymore. `take()` runs exactly once either
            // way — the second binding is reached only when the first
            // matched.
            if let Some(p) = self.pending.take()
                && let Some(e) = latest.and_then(|s| s.entities.iter().find(|e| e.token == p.token))
            {
                let _ = cmd_tx.send(Command::Update {
                    entity: e.id,
                    shape: None,
                    immovable: Some(false),
                });
            }
            // Count from the CURRENT observation, not a live tally: the
            // prompt reports what it is about to destroy, and the answer
            // may come a second later.
            self.clear_prompt = Some(ordered.len() as u32);
            return self.controlled;
        }

        if self.clear_prompt.is_some() {
            if is_key_pressed(KeyCode::Y) {
                // Confirmed: retire every body in one command. The world
                // empties one tick later, when the next snapshot lands.
                let _ = cmd_tx.send(Command::Clear);
                self.clear_prompt = None;
            } else if is_key_pressed(KeyCode::N) || is_key_pressed(KeyCode::Escape) {
                // Backed out: nothing was sent, the world is untouched.
                self.clear_prompt = None;
            }
            // Prompt stays up on any other key — the answer is Y/N or
            // nothing, and a stray keystroke is not consent to destroy.
            return self.controlled;
        }

        // --- Help overlay ----------------------------------------------------
        // `h` toggles the list of controls, ESC closes it. Pure UI: no command
        // is sent, and the world keeps simulating while it is open, so help
        // is something you can consult mid-play rather than a pause menu.
        //
        // Ignored while the clear prompt is up: two modal things at once would
        // make "what does a key do right now?" ambiguous, and ESC already
        // means "back out" there.
        if self.clear_prompt.is_none() {
            if is_key_pressed(KeyCode::H) {
                self.help_open = !self.help_open;
            } else if self.help_open && is_key_pressed(KeyCode::Escape) {
                self.help_open = false;
            }
        }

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
        if is_mouse_button_pressed(MouseButton::Left) && cmd_held {
            let (mx, my) = mouse_position();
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

        // --- Click: aim, or despawn -----------------------------------------
        // A plain click is an AIM, not a thrust: it moves the control
        // anchor to the body under the cursor. Shift+click RETIRES that
        // body instead — one command, `Despawn`, addressed at the handle
        // the engine minted for it.
        //
        // Clicking empty space keeps the anchor as it was rather than
        // dropping control: a miss on a 10 px target should not cost you
        // the body you were flying. The self-healing pass below still
        // repairs a genuinely stale anchor (despawned, cleared, or gone).
        //
        // These consume the click — neither aims nor thrusts fire in the
        // same frame, so a Shift+click cannot both retire a body and
        // light its force on the way out.
        let mut retiring: Option<EntityId> = None;

        if is_mouse_button_pressed(MouseButton::Left) && !cmd_held {
            let (mx, my) = mouse_position();
            let picked = Self::pick(&ordered, mx, my);

            if shift_held {
                if let Some(id) = picked {
                    let _ = cmd_tx.send(Command::Despawn { entity: id });
                    retiring = Some(id);
                }
            } else if let Some(id) = picked {
                self.controlled = Some(id);
            }
        }

        // --- Detonate -------------------------------------------------------
        // Cmd+T detonates the controlled body: a blast originates where it
        // stands and throws every other body away from that point, hardest at
        // close range, and the body that went off is retired by its own
        // explosion. Two commands, because they are two decisions: `Radial` is
        // the field the engine computes, `Despawn` is the intent to destroy
        // the anchor. Sending the position rather than a handle is what lets
        // the same command serve a gravity well aimed at empty space.
        //
        // The origin is read off the CURRENT observation — one tick behind,
        // which is the only position available on this side and the same one
        // the user is looking at. A body that moved since the snapshot was
        // taken is blasted from where it appeared, not from where it is.
        //
        // Skipped while a spawn is being grown: the body is still pinned and
        // the button may still be down, and the hold-to-grow pass above has
        // just settled it.
        if cmd_held && is_key_pressed(KeyCode::T)
            && self.pending.is_none()
            && let Some(id) = self.controlled
            && let Some(e) = ordered.iter().find(|e| e.id == id)
        {
            let _ = cmd_tx.send(Command::Radial {
                origin: e.position,
                strength: BLAST_STRENGTH,
                away: true,
            });
            let _ = cmd_tx.send(Command::Despawn { entity: id });
            retiring = Some(id);
        }

        // (Re)seed the anchor when it is missing or has gone stale. Prefer
        // the token entity (the first-spawned, i.e. "the" controlled one);
        // fall back to the first body in order.
        //
        // `retiring` steps around a body despawned in this very frame: the
        // snapshot still lists it (the engine has not seen the command
        // yet), so without this the reseed would hand control straight
        // back to a corpse — it would then go stale a tick later and fall
        // through anyway, after one frame of pointing at nothing.
        let stale = match self.controlled {
            Some(id) => !ordered.iter().any(|e| e.id == id),
            None => true,
        };
        if stale {
            let want_token = self.controlled_token;
            let alive = || ordered.iter().filter(|e| Some(e.id) != retiring);
            self.controlled = alive()
                .find(|e| Some(e.token) == want_token)
                .or_else(|| alive().next())
                .map(|e| e.id);
        }

        // --- Thrust ---------------------------------------------------------
        // Hold left click with no modifier, toward the cursor.
        // Fire-and-forget: if the handle went stale, the engine drops it.
        //
        // The frame a click LANDS is spent aiming or despawning, so thrust
        // waits until the button has been held past that frame: pressing
        // on a body selects it and starts pulling it toward the cursor in
        // the same instant, which would make selecting and thrusting the
        // same gesture. `is_mouse_button_pressed` is true only on the press
        // frame, so holding still thrusts from the next frame on.
        if left_held && !cmd_held && !is_mouse_button_pressed(MouseButton::Left) {
            let Some(id) = self.controlled else {
                return self.controlled;
            };
            if let Some(e) = ordered.iter().find(|e| e.id == id) {
                let (mx, my) = mouse_position();
                let dir = Vec2::new(mx, my) - e.position;
                let distance = dir.length();
                if distance > REST_LENGTH {
                    // Rubber band: tension is zero until the band is
                    // stretched past its rest length, then grows with
                    // the stretch — a Hooke's-law linear term plus a
                    // cubic term that stiffens as the band stretches far.
                    //
                    // Tuned so the band can lift the heaviest body
                    // (a ~57px box, mass ~128) from closer range: that
                    // needs a force of mass x gravity = ~51,200, and these
                    // constants give ~25,800 at 300px. The band reaches
                    // that force at ~430px, so very heavy bodies need a
                    // tighter pull — a deliberate trade for letting light
                    // bodies respond snappily.
                    let stretch = distance - REST_LENGTH;
                    let linear_component = stretch * 5.0;
                    let cubic_component = stretch.powi(3) * 0.0009;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an owned snapshot for the pick tests. Only `id`, `position`
    /// and `shape` matter to `pick`; the rest is filler.
    fn snapshot(entities: &[(EntityId, Vec2, Shape)]) -> Vec<EntitySnapshot> {
        entities
            .iter()
            .map(|(id, position, shape)| EntitySnapshot {
                id: *id,
                shape: *shape,
                position: *position,
                velocity: Vec2::ZERO,
                force_active: false,
                token: id.index,
            })
            .collect()
    }

    const A: EntityId = EntityId { index: 1, generation: 0 };
    const B: EntityId = EntityId { index: 2, generation: 0 };

    #[test]
    fn pick_hits_the_body_under_the_cursor() {
        let owned = snapshot(&[(A, Vec2::new(100.0, 100.0), Shape::Circle { radius: 20.0 })]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();
        assert_eq!(Input::pick(&refs, 100.0, 100.0), Some(A), "dead centre");
        assert_eq!(Input::pick(&refs, 110.0, 100.0), Some(A), "inside the radius");
        assert_eq!(Input::pick(&refs, 0.0, 0.0), None, "nowhere near");
    }

    #[test]
    fn pick_reaches_a_halo_past_the_footprint() {
        let owned = snapshot(&[(A, Vec2::new(0.0, 0.0), Shape::Circle { radius: 10.0 })]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();

        // Just past the edge but inside the tolerance band: still a hit,
        // because small bodies have to stay clickable.
        assert_eq!(Input::pick(&refs, 15.0, 0.0), Some(A), "within tolerance");
        // Beyond the band: a miss.
        assert_eq!(Input::pick(&refs, 17.0, 0.0), None, "outside tolerance");
    }

    #[test]
    fn pick_prefers_the_body_youre_most_inside_of() {
        // A big body at the origin and a small one to the right. `pick`
        // compares signed distance (centre distance minus reach), so the
        // body the cursor is DEEPEST inside wins — not the one whose
        // centre is nearer.
        let owned = snapshot(&[
            (A, Vec2::new(0.0, 0.0), Shape::Circle { radius: 30.0 }),
            (B, Vec2::new(60.0, 0.0), Shape::Circle { radius: 5.0 }),
        ]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();

        // Cursor at (24, 0): inside A (6 units in) and nowhere near B.
        assert_eq!(Input::pick(&refs, 24.0, 0.0), Some(A), "inside the big body");
        // Cursor on the small body: the big one is out of reach entirely.
        assert_eq!(Input::pick(&refs, 60.0, 0.0), Some(B), "on the small body");
        // Cursor between them belongs to whichever surface is nearer.
        assert_eq!(Input::pick(&refs, 33.0, 0.0), Some(A), "nearer surface wins");
        assert_eq!(Input::pick(&refs, 200.0, 0.0), None, "nothing in range");
    }

    #[test]
    fn pick_is_stable_when_bodies_overlap() {
        // Both bodies cover the cursor at the same distance. The tie-break
        // is position, never arena order — so the answer must not change
        // when the slots are listed the other way round.
        let of = snapshot(&[
            (A, Vec2::new(10.0, 0.0), Shape::Circle { radius: 20.0 }),
            (B, Vec2::new(-10.0, 0.0), Shape::Circle { radius: 20.0 }),
        ]);
        let or_ = snapshot(&[
            (B, Vec2::new(-10.0, 0.0), Shape::Circle { radius: 20.0 }),
            (A, Vec2::new(10.0, 0.0), Shape::Circle { radius: 20.0 }),
        ]);
        let forward: Vec<&EntitySnapshot> = of.iter().collect();
        let reversed: Vec<&EntitySnapshot> = or_.iter().collect();

        let first = Input::pick(&forward, 0.0, 0.0);
        let second = Input::pick(&reversed, 0.0, 0.0);
        assert_eq!(first, second, "pick must not depend on arena order");
        assert_eq!(first, Some(B), "lower position wins the tie");
    }

    #[test]
    fn pick_reaches_a_box_by_its_circumradius() {
        // A box hit-tests on the same circle as a circle of the same
        // circumradius, so boxes are as clickable as circles.
        let half = 10.0;
        let owned = snapshot(&[(A, Vec2::ZERO, Shape::Box { half_extents: Vec2::splat(half) })]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();

        // Along an axis: the edge is at `half`, well inside the pick
        // circle, so a click just outside the face still lands.
        assert_eq!(Input::pick(&refs, half + 1.0, 0.0), Some(A), "just past the face");

        // The corner is further out than the face — it must still be
        // reachable. That is the whole point of hit-testing a box by its
        // circumradius instead of its half-width.
        let reach = half * std::f32::consts::SQRT_2 + PICK_TOLERANCE;
        assert_eq!(Input::pick(&refs, reach - 1.0, 0.0), Some(A), "corner region reachable");
        assert_eq!(Input::pick(&refs, reach + 1.0, 0.0), None, "past the pick circle");
    }

    #[test]
    fn pick_of_an_empty_world_is_none() {
        let owned = snapshot(&[]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();
        assert_eq!(Input::pick(&refs, 0.0, 0.0), None);
    }
}