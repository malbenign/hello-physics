//! The controller: input state machine, gesture routing, modal overlays.
//!
//! Owns the input state machine: the spawn-token counter, the control
//! anchor (aimed by click), the despawn gesture, and the modifier routing
//! that turns raw input into `Command`s.
//!
//! It runs on the SAME thread as the renderer, and that is not an
//! oversight: macroquad pumps input events on the thread that owns the
//! window, so there is no input to read on any other thread. Input is
//! SAMPLED once per frame, at the same instant as everything else.

mod band;
pub(crate) mod fill;
mod fuse;
mod pick;

use band::{resolve_doomed, start, BandHold};
use fill::{
    Random, SPAWN_HALF, SPAWN_RADIUS, MAX_RADIUS, GROWTH_RATE,
    FILL_RATE,
};
pub use fuse::{
    PendingBlast, FUSE_FLASHES, FUSE_TOTAL, FUSE_LIT, FUSE_DARK, BLAST_STRENGTH,
};
pub use pick::pick_reach;

use crate::messages::{Command, EntityId, EntitySnapshot, Shape, Snapshot};
use macroquad::prelude::*;
use std::sync::mpsc::Sender;

use fill::{fill_extent, fill_spawn_point};
use fuse::{is_armed, reap_fuses, successor};
use pick::pick;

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
    /// Whether Cmd+F is raining random bodies into the world. A TOGGLE, so
    /// it is stored here rather than derived from a held key: the intent
    /// has to outlive the frame, exactly like the control anchor. The
    /// engine never learns fill exists — it only ever sees `Spawn`s.
    filling: bool,
    /// Seconds of wall-clock accumulated toward the next fill body. Only
    /// meaningful while `filling`; carries no state that matters once the
    /// rain stops, so it is reset on toggle rather than drained.
    fill_timer: f32,
    /// Whether the engine was last told to pause or resume. Held so the
    /// frame sends a command only when the modal state actually CHANGED,
    /// rather than re-asserting the same level sixty times a second.
    ///
    /// This is the app's copy of the engine's latch, kept only as an
    /// optimisation: `Command::Pause`/`Resume` are idempotent, so a stale
    /// value here costs at most one redundant command, never a wrong world.
    paused: bool,
    /// Source of the fill's randomness, reseeded per process by the
    /// standard library. Held as state rather than rebuilt per drop so the
    /// draws come from one stream instead of one stream per body.
    rng: Random,
    /// Detonations that have been ARMED but not yet fired. Cmd+T used to fire
    /// on the keypress; it now counts down first, so the intent is visible
    /// before it is acted on.
    ///
    /// A LIST, not one slot: arming does not block arming, so Cmd+T can be
    /// tapped repeatedly and every press sets its own body alight. The old
    /// single slot made the second press a no-op, which read as a dropped
    /// keypress rather than a rule.
    ///
    /// App-side for the same reason the clear prompt is: the engine has no
    /// notion of a fuse and never learns one exists. It will still see
    /// exactly two commands per fuse when the timer expires, `Radial` and
    /// `Despawn`.
    pending_blasts: Vec<PendingBlast>,
    /// A thrust hold in progress: the anchor spawn we sent, the body the
    /// band pulls, and the anchor's handle once the engine has minted it.
    /// `None` when the left button is not held. The engine never learns
    /// the gesture exists — it sees a tiny immovable marker body, an
    /// `Update` per held frame, and one `AttachBand`.
    band_hold: Option<BandHold>,
    /// A thrust anchor released before the engine minted it: its `Spawn`
    /// is still in flight and nobody knows the handle to retire, so the
    /// token is parked here and the anchor is despawned the frame the
    /// engine publishes it. Drained on sight at the top of every frame,
    /// so it never outlives the engine's publish latency — which is also
    /// why a hold and a doomed token are never pending at once.
    doomed_anchor: Option<u32>,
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
            filling: false,
            fill_timer: 0.0,
            paused: false,
            rng: Random::new(),
            pending_blasts: Vec::new(),
            band_hold: None,
            doomed_anchor: None,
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
    ///
    /// Suspending INPUT is not the same as freezing the SIMULATION; the
    /// engine's own tick loop kept running, which is why the prompt used to
    /// be drawn over a world that kept falling. See [`Input::wants_pause`].
    pub fn confirming(&self) -> bool {
        self.clear_prompt.is_some()
    }

    /// Every body whose fuse is burning, each with its progress `0.0..=1.0`,
    /// for the renderer to flash. Several at once: arming does not block
    /// arming, so tapping Cmd+T lights a different body each time.
    ///
    /// Read-only, and the same bargain as the clear prompt: input decides
    /// WHEN the blasts happen, the renderer only draws the countdown. The
    /// progress is `0.0..=1.0` rather than raw seconds so the drawing side
    /// never has to know the rhythm table.
    ///
    /// All fuses share one rhythm but each has its own clock, since they were
    /// armed on different frames — a list of (handle, progress) lets them
    /// flash out of step, which is what makes a rapid tap read as several
    /// separate charges rather than one.
    pub fn pending_blasts(&self) -> impl Iterator<Item = (EntityId, f32)> + '_ {
        self.pending_blasts
            .iter()
            .map(|b| (b.entity, b.elapsed / FUSE_TOTAL))
    }

    /// Whether a given body has a fuse burning and so cannot be picked or
    /// controlled. Read by [`Input::pick`] to keep an armed body out of
    /// reach — it is committed to going off, and letting the user grab it
    /// again would make "what is this body supposed to do now?" ambiguous.
    fn is_armed(&self, id: EntityId) -> bool {
        is_armed(&self.pending_blasts, id)
    }

    /// Drop the fuses marked `dead`, compacting in place so survivors keep
    /// their arm order — and therefore their staggered flashing.
    ///
    /// This exists because the obvious implementation is wrong. Collecting the
    /// indices of dead entries and calling `remove(i)` on each looks correct and
    /// is not: `remove` shifts the tail down, so every recorded index after the
    /// first removal points at a different fuse. With two fuses expiring on the
    /// same frame — routine once several are armed in quick succession — the
    /// second despawn lands on a LIVE body, which read as the world randomly
    /// resetting. Marking first and filtering afterwards cannot drift.
    fn reap_fuses(&mut self, dead: &[bool]) {
        reap_fuses(&mut self.pending_blasts, dead);
    }

    /// Whether the help overlay is showing, for the renderer to draw.
    /// Read-only: `update` owns the `h` key and is the only thing that
    /// changes it.
    pub fn help_open(&self) -> bool {
        self.help_open
    }

    /// Whether ANY modal overlay is up, and so the world should be frozen.
    ///
    /// A single LEVEL rather than a per-overlay test, because more than one
    /// reason to pause can hold at once — help can be open while the clear
    /// prompt is up — and the world must stay frozen until the LAST of them
    /// lets go. Deriving it here rather than in the renderer keeps the
    /// rule in one place: the renderer asks "should this be paused?" and
    /// never learns which overlays exist.
    ///
    /// Help is included deliberately. It used to be a read-only panel that
    /// left the world simulating behind it, which meant opening it mid-play
    /// to check a keybinding let the world run on while you read — the
    /// bodies you were asking about had moved by the time you closed it.
    pub fn wants_pause(&self) -> bool {
        self.clear_prompt.is_some() || self.help_open
    }

    /// Tell the engine to freeze or unfreeze the world to match the current
    /// modal state. Call once per frame, AFTER the key handling below has
    /// run, so the level reflects the overlays as they now stand.
    ///
    /// Only sends on a CHANGE. The engine's latch makes a repeat harmless,
    /// but a channel is not free and sixty identical commands a second would
    /// be noise; the `paused` field is the app's copy of that latch.
    ///
    /// Kept out of [`Input::update`] on purpose: that method RETURNS EARLY
    /// while the clear prompt is up, so anything needing to run on every
    /// frame — including the transition OUT of a pause — would be skipped
    /// exactly when it matters. Making the caller own the call makes the
    /// ordering visible instead of implicit.
    pub fn sync_pause(&mut self, cmd_tx: &Sender<Command>) {
        let want = self.wants_pause();
        if want != self.paused {
            self.paused = want;
            let _ = cmd_tx.send(if want { Command::Pause } else { Command::Resume });
        }
    }

    /// Drop one body of random shape and size along the top edge into the
    /// world.
    ///
    /// Deliberately NOT tracked as a `pending` spawn: hold-to-grow pins the
    /// body and resizes it every frame, and a fill body should do neither —
    /// it is meant to fall. So this only spends a token and sends the
    /// command, and the token it spends is one the reseed will never look
    /// for, since `controlled_token` is set once by the first real spawn.
    fn drop_random(&mut self, cmd_tx: &Sender<Command>) {
        // Shape is a coin toss; size is drawn from the biased curve, so the
        // mid band is most common and the extremes thin out toward both ends.
        // Both shapes draw the same extent, which keeps a radius-20 circle
        // and a half-extent-20 box in the same size class.
        let extent = fill_extent(&mut self.rng);
        let shape = if self.rng.next() < 0.5 {
            Shape::Box { half_extents: Vec2::new(extent, extent) }
        } else {
            Shape::Circle { radius: extent }
        };

        // Always the top edge — see `fill_spawn_point`. The reach is passed in
        // so a large body is inset far enough to land fully on-screen.
        let reach = pick_reach(shape);
        let (w, h) = (screen_width(), screen_height());
        let position = fill_spawn_point(&mut self.rng, reach, w, h);

        let _ = cmd_tx.send(Command::Spawn {
            position,
            velocity: Vec2::ZERO,
            shape,
            token: self.next_token,
            marker: false,
        });
        self.next_token += 1;
    }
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

        // --- Doomed anchor --------------------------------------------------
        // A thrust released before the engine minted its anchor left a
        // `Spawn` in flight with no handle to retire it: the token waits
        // here, and the frame the engine publishes the anchor it is
        // despawned on sight rather than attached. This runs BEFORE the
        // clear-prompt return, so the world never carries a doomed
        // anchor — not even while a question is up.
        if let Some(token) = self.doomed_anchor
            && resolve_doomed(cmd_tx, token, &ordered)
        {
            self.doomed_anchor = None;
        }

        // --- Band anchor: one binding per frame ------------------------------
        // The band's dragged anchor — the cursor's stand-in — is bound ONCE
        // here and excluded at EVERY control-selection site below: pick, the
        // fuse-successor draw, and the reseed. A site added later reuses this
        // binding instead of re-reading `band_hold`, so the anchor cannot be
        // missed at a fourth site the way it was at the successor draw.
        let band_anchor = self.band_hold.as_ref().and_then(|h| h.anchor);

        // --- Clear confirmation ---------------------------------------------
        // Cmd+R ASKS before it clears: it is destructive, and one
        // mis-keystroke should not empty the world. Y clears, N or Escape
        // backs out; anything else is ignored.
        //
        // This runs BEFORE the rest of input and the rest RETURNS while
        // the prompt is up, so no gesture reaches the world mid-question: no
        // spawn, no aim, no thrust — the click that answers must not also do
        // something to the world.
        //
        // The WORLD is frozen too, and that is a separate mechanism: input
        // being suspended never stopped the engine's own tick loop, so the
        // prompt used to be drawn over a world that kept falling. See
        // `Input::wants_pause` and `Command::Pause`.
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
                    position: None,
                });
            }
            // The band hold settles too: the mouse may still be down when
            // Cmd+R lands, and while the prompt is up input returns early,
            // so the release that would settle the hold may never come.
            // Settle it here or the band stays attached forever.
            if let Some(hold) = self.band_hold.take()
                && let Some(token) = hold.settle(cmd_tx)
            {
                self.doomed_anchor = Some(token);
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
        // describes the overlay itself, so the engine only ever hears the
        // Pause/Resume that following it implies.
        //
        // The world is FROZEN while it is open, like the clear prompt: reading
        // a keybinding mid-play used to let the bodies you were asking about
        // fall away behind the panel.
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

        // --- Fill ------------------------------------------------------------
        // Cmd+F toggles a rain of random bodies. A TOGGLE rather than a held
        // key, like the help overlay: the intent outlives the frame, and the
        // key that turned it on is not the thing that should stop it.
        //
        // Ignored while the clear prompt is up, for the same reason help is:
        // two modal things at once makes "what does a key do right now?"
        // ambiguous, and Cmd+F is not consent to start a rain the prompt
        // might immediately clear.
        if self.clear_prompt.is_none() && cmd_held && is_key_pressed(KeyCode::F) {
            self.filling = !self.filling;
            // Start the next drop immediately when switching on, so the
            // first body lands on the frame the key is pressed rather than
            // after a full interval of waiting.
            self.fill_timer = 0.0;
        }

        // Emit on a wall-clock accumulator, not every Nth frame: at 3/sec a
        // frame counter would rain twice as fast on a 120 Hz display. The
        // timer only advances while filling, so a paused rain keeps no debt
        // it would then pay out in a burst when it resumes.
        //
        // Held while the world is frozen. The engine still accepts `Spawn`
        // during a pause — commands are not suspended — so a rain that kept
        // firing would pile bodies up at the ceiling and dump them all at
        // once the moment the overlay closed. Holding the timer means the
        // rain resumes where it left off, with nothing banked.
        if self.filling && !self.wants_pause() {
            self.fill_timer += frame_dt;
            let interval = 1.0 / FILL_RATE;
            while self.fill_timer >= interval {
                self.fill_timer -= interval;
                self.drop_random(cmd_tx);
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
                marker: false,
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
                        position: None,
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
                        position: None,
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
        let mut retiring: Vec<EntityId> = Vec::new();

        if is_mouse_button_pressed(MouseButton::Left) && !cmd_held {
            let (mx, my) = mouse_position();
            // Armed bodies are off the menu: a body with a fuse burning is
            // committed, and clicking it again should not pull it back into
            // control. The pick falls through to whatever is behind it, or to
            // nothing if the armed body was the only one there.
            //
            // The dragged anchor is off the menu too: it rides under the
            // cursor, and without the exclusion a click near it would
            // control the dot instead of the body under it. It is excluded
            // through the frame's single `band_anchor` binding — the same
            // one the successor draw and the reseed use.
            let picked = pick(&ordered, mx, my, &|id| self.is_armed(id) || Some(id) == band_anchor);

            if shift_held {
                if let Some(id) = picked {
                    let _ = cmd_tx.send(Command::Despawn { entity: id });
                    retiring.push(id);
                }
            } else if let Some(id) = picked {
                self.controlled = Some(id);
            }
        }

        // --- Detonate -------------------------------------------------------
        // Cmd+T ARMED a detonation: the controlled body flashes twice slowly,
        // then three times quickly, and only then goes off. Two commands fire
        // at the end, because they are two decisions: `Radial` is the field the
        // engine computes, `Despawn` is the intent to destroy the anchor.
        // Sending the position rather than a handle is what lets the same
        // command serve a gravity well aimed at empty space.
        //
        // The fuse is a countdown rather than an instant blast because the
        // animation is the point: a charge you can see coming reads as
        // deliberate, where a body vanishing on the keypress reads as a bug.
        // The engine never learns a fuse exists — it sees the same two
        // commands, just later.
        //
        // ARMING DOES NOT BLOCK ARMING. Each press lights the body currently
        // under control and immediately hands control to a DIFFERENT body, so
        // a second Cmd+T arms a second body rather than being swallowed. That
        // is what makes the gesture chainable: tap, tap, tap and several
        // charges go off in sequence.
        //
        // Skipped while a spawn is being grown: the body is still pinned and
        // the button may still be down, and the hold-to-grow pass above has
        // just settled it.
        if cmd_held && is_key_pressed(KeyCode::T)
            && self.pending.is_none()
            && let Some(id) = self.controlled
            && !self.is_armed(id)
            && ordered.iter().any(|e| e.id == id)
        {
            // Deliberately NOT pinned. An armed body keeps simulating — it
            // falls, gets shoved, bounces — and only the blast is withheld
            // from it. Freezing it would have read the fuse as a pause in the
            // world rather than a body that is about to stop existing.
            //
            // The consequence is that the blast has to originate where the body
            // IS at expiry, not where it stood when armed, so `PendingBlast`
            // tracks its handle and nothing else.

            // HAND CONTROL OFF, immediately. The armed body is now unselectable
            // (`pick` skips it), so leaving the anchor on it would point control
            // at a body the user can no longer reach, and thrust would keep
            // firing forces at something committed to exploding.
            //
            // The successor is an ARBITRARY survivor, drawn at random rather
            // than taken in reading order. The positional rule it replaced
            // picked the leftmost body, but `ordered` is re-derived from live
            // positions every frame, so "leftmost" was whichever body happened
            // to be furthest left once gravity had had its say — which reads as
            // erratic rather than as a rule. A draw states the intent plainly:
            // any one of the bodies that can still take control.
            //
            // Three exclusions still apply, and they are the reason this is a
            // filter rather than a raw shuffle: the armed body is no longer
            // pickable, and so is any body already lit — handing control back
            // to a lit body would just get undone by the next frame's
            // handover — and so is the band's dragged anchor, the cursor's
            // stand-in, never a body to fly. The token body is excluded the
            // same way, by being frequently still armed.
            //
            // The reseed below is deliberately still positional. It runs on
            // every frame the anchor is stale, where a random draw would make
            // control flicker between bodies instead of settling on one.

            // The draw is a method so the exclusion set is testable headlessly
            // and stated in one place; `band_anchor` is the frame's single
            // binding, passed in rather than re-read so the draw cannot drift
            // from pick and the reseed.
            self.controlled = self.draw_successor(&ordered, id, band_anchor);

            self.pending_blasts.push(PendingBlast { entity: id, elapsed: 0.0 });
        }

        // Advance every burning fuse. Each target is re-checked EVERY frame:
        // it may have been despawned, cleared, or retired by a Shift+click
        // since it was armed, and a blast aimed at a corpse is worse than no
        // blast — the user would see nothing happen after waiting.
        //
        // Dead or expired entries are MARKED and filtered out afterwards, rather
        // than collected as indices and removed. That distinction is a real bug
        // fix, not a style choice: `Vec::remove(i)` shifts the tail down, so a
        // second removal at a recorded index lands on the wrong fuse. Two
        // fuses expiring on the same frame — routine when several are armed in
        // quick succession — would despawn a LIVE body instead of the second
        // expired one, which read as the world randomly resetting.
        let mut dead: Vec<bool> = vec![false; self.pending_blasts.len()];
        for (i, fuse) in self.pending_blasts.iter_mut().enumerate() {
            if !ordered.iter().any(|e| e.id == fuse.entity) {
                // Gone already — dropped, cleared, or Shift+clicked. Nothing to
                // fire, and no blast: the user asked for a body that no longer
                // exists, and the honest answer is to do nothing.
                dead[i] = true;
                continue;
            }
            fuse.elapsed += frame_dt;
            if fuse.elapsed >= FUSE_TOTAL {
                dead[i] = true;
                // Only fire where it actually IS. The body is NOT pinned, so it
                // has moved during the countdown and the remembered spawn
                // position would put the blast somewhere else entirely. The
                // alive check above guarantees this lookup succeeds.
                if let Some(e) = ordered.iter().find(|e| e.id == fuse.entity) {
                    let _ = cmd_tx.send(Command::Radial {
                        origin: e.position,
                        strength: BLAST_STRENGTH,
                        away: true,
                    });
                }
                let _ = cmd_tx.send(Command::Despawn { entity: fuse.entity });

                // Step the anchor around this body too: the snapshot still
                // lists it for one more tick, and control must not be left
                // pointing at a corpse that is only halfway through its removal.
                retiring.push(fuse.entity);
            }
        }
        if dead.iter().any(|d| *d) {
            self.reap_fuses(&dead);
        }

        // (Re)seed the anchor when it is missing or has gone stale. Prefer
        // the token entity (the first-spawned, i.e. "the" controlled one);
        // fall back to the first body in order.
        //
        // `retiring` steps around bodies despawned in this very frame: the
        // snapshot still lists them (the engine has not seen the command
        // yet), so without this the reseed would hand control straight
        // back to a corpse — it would then go stale a tick later and fall
        // through anyway, after one frame of pointing at nothing.
        //
        // A LIST because more than one fuse can expire on the same frame, and
        // several bodies can retire from a single click.
        //
        // Still-armed bodies are excluded too. Control has just been handed
        // off one, and the anchor must not fall back onto a body that is
        // committed to exploding — the user would be flying something that is
        // about to be deleted out from under them.
        let stale = match self.controlled {
            Some(id) => !ordered.iter().any(|e| e.id == id),
            None => true,
        };
        if stale {
            let want_token = self.controlled_token;
            // The dragged anchor is never a control anchor, stale or not:
            // it is the cursor's stand-in, not a body to fly — excluded
            // through the frame's single `band_anchor` binding again.
            let alive = || {
                ordered
                    .iter()
                    .filter(|e| {
                        !retiring.contains(&e.id)
                            && !self.is_armed(e.id)
                            && Some(e.id) != band_anchor
                    })
            };
            self.controlled = alive()
                .find(|e| Some(e.token) == want_token)
                .or_else(|| alive().next())
                .map(|e| e.id);
        }

        // --- Thrust ---------------------------------------------------------
        // Hold left click with no modifier: the engine strings a rubber
        // band between the controlled body and a tiny immovable anchor
        // dragged to the cursor, and the band's tension does the pulling.
        // The app computes NO force at all — it spawns the anchor, drags
        // it once per held frame, and lets the engine's band law do the
        // work. That is the whole point of the band.
        //
        // The frame a click LANDS is spent aiming or despawning, so the
        // hold waits until the button has been held past that frame:
        // pressing on a body selects it and starts pulling it toward the
        // cursor in the same instant, which would make selecting and
        // thrusting the same gesture. `is_mouse_button_pressed` is true
        // only on the press frame, so holding still thrusts from the next
        // frame on.
        if left_held && !cmd_held && !is_mouse_button_pressed(MouseButton::Left) {
            if self.band_hold.is_none() {
                let Some(id) = self.controlled else {
                    return self.controlled;
                };
                let (mx, my) = mouse_position();
                self.band_hold = Some(start(cmd_tx, Vec2::new(mx, my), id, self.next_token));
                self.next_token += 1;
            }
            // Drag the anchor to the cursor. On the hold's first frame the
            // anchor is not in the snapshot yet (one tick of latency):
            // `advance` skips until the engine has minted it, and the
            // `Spawn` already sent means nothing is lost.
            if let Some(hold) = self.band_hold.as_mut() {
                let (mx, my) = mouse_position();
                hold.advance(cmd_tx, Vec2::new(mx, my), &ordered);
            }
        } else if let Some(hold) = self.band_hold.take() {
            // Released (or Cmd came down): detach the band and retire the
            // anchor — or, if the engine never minted it, doom the token
            // so the frame the anchor appears it is despawned instead of
            // used. Without that, a fast click could orphan an immovable
            // dot: the spawn is in flight, and nobody knows the handle.
            if let Some(token) = hold.settle(cmd_tx) {
                self.doomed_anchor = Some(token);
            }
        }

        self.controlled
    }

    /// Hand control off after arming `id`: the fuse-successor draw.
    ///
    /// The candidate set leaves out three kinds of body: `id` itself, which
    /// is committed to going off; every body already lit, for the same
    /// reason; and the band's dragged anchor — the cursor's stand-in, never
    /// a body to fly. The anchor is the exclusion the arming path used to
    /// miss: arm a fuse mid-thrust and, when the exploding body is the only
    /// other one left, the candidate set is exactly the anchor, so control
    /// landed on the immovable dot for the rest of the hold — and the next
    /// Cmd+T armed the dot, which read as the anchor being "selected".
    /// `pick` and the reseed exclude it the same way.
    ///
    /// `band_anchor` is the frame's single binding (see `update`), passed in
    /// rather than re-read from `band_hold` so the draw cannot drift from the
    /// other two sites. With no candidate left, control becomes `None` and
    /// the reseed restores it when the world next has a body that can hold it.
    fn draw_successor(
        &mut self,
        ordered: &[&EntitySnapshot],
        id: EntityId,
        band_anchor: Option<EntityId>,
    ) -> Option<EntityId> {
        // Copied into a local first, because the draw takes `&mut self.rng`:
        // a small list by handle alone, and the copy keeps the two borrows
        // plainly disjoint rather than threading them through a temporary.
        let burning: Vec<EntityId> =
            self.pending_blasts.iter().map(|b| b.entity).collect();
        successor(
            ordered.iter().copied(),
            id,
            &|e| burning.contains(&e) || Some(e) == band_anchor,
            &mut self.rng,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// whole enum and, through it, onto `Shape` and `Vec2`, purely to satisfy
    /// an assertion.
    fn classify(c: &Command) -> &'static str {
        match c {
            Command::Pause => "pause",
            Command::Resume => "resume",
            _ => "other",
        }
    }

    /// Drain a receiver into a Vec of labels.
    fn drain(rx: &std::sync::mpsc::Receiver<Command>) -> Vec<&'static str> {
        let mut out = Vec::new();
        while let Ok(c) = rx.try_recv() {
            out.push(classify(&c));
        }
        out
    }

    #[test]
    fn a_plain_world_is_not_paused() {
        // No overlay up: the world runs. Everything else in the suite depends
        // on this, since a stray pause would freeze the simulation under test.
        let input = Input::new();
        assert!(!input.wants_pause());
        assert!(!input.confirming());
        assert!(!input.help_open());
    }

    #[test]
    fn the_clear_prompt_freezes_the_world() {
        // This is the bug: the prompt was drawn over a world that kept
        // falling, because suspending INPUT is not the same as suspending
        // the engine's own tick loop.
        let mut input = Input::new();
        input.clear_prompt = Some(3);
        assert!(input.wants_pause(), "the prompt must hold the world still");
        assert!(input.confirming());
    }

    #[test]
    fn the_help_overlay_freezes_the_world() {
        // The new requirement, and the same reasoning: reading a keybinding
        // mid-play used to let the bodies you asked about fall away behind
        // the panel.
        let mut input = Input::new();
        input.help_open = true;
        assert!(input.wants_pause(), "help must hold the world still");
    }

    #[test]
    fn closing_both_overlays_releases_the_freeze() {
        // The world must come back, or the app is bricked behind a modal.
        let mut input = Input::new();
        input.help_open = true;
        assert!(input.wants_pause());
        input.help_open = false;
        assert!(!input.wants_pause(), "closing help must resume the world");
    }

    #[test]
    fn help_over_a_prompt_keeps_the_world_frozen_until_both_close() {
        // Two reasons to pause at once. A per-overlay test would resume the
        // world when the FIRST one closed; the level must outlive both.
        let mut input = Input::new();
        input.help_open = true;
        input.clear_prompt = Some(2);
        assert!(input.wants_pause());

        input.help_open = false;
        assert!(input.wants_pause(), "the prompt is still up");

        input.clear_prompt = None;
        assert!(!input.wants_pause(), "both are gone, so the world may run");
    }

    #[test]
    fn sync_pause_sends_once_on_change_and_is_silent_otherwise() {
        // The engine latches, so a repeat is harmless — but sixty identical
        // commands a second would be noise, and the transition is what the
        // engine actually needs to hear about.
        let (tx, rx) = std::sync::mpsc::channel();
        let mut input = Input::new();

        // Steady state: nothing to say, sixty frames running.
        for _ in 0..60 {
            input.sync_pause(&tx);
        }
        assert!(drain(&rx).is_empty(), "an unchanged level must not be re-sent");

        // Opening an overlay announces itself once.
        input.help_open = true;
        input.sync_pause(&tx);
        assert_eq!(drain(&rx), vec!["pause"]);

        // Re-asserting the same state says nothing.
        input.sync_pause(&tx);
        assert!(drain(&rx).is_empty(), "the same level must not be re-sent");

        // Closing it announces the release, once.
        input.help_open = false;
        input.sync_pause(&tx);
        assert_eq!(drain(&rx), vec!["resume"]);

        // And it stays quiet again.
        input.sync_pause(&tx);
        assert!(drain(&rx).is_empty());
    }

    #[test]
    fn the_first_sync_of_a_frozen_world_still_announces_it() {
        // `paused` starts false and no overlay is up, so the opening frame is
        // silent. If an overlay were ALREADY up on that first call — a prompt
        // answered before the first sync — the level must still go out, or
        // the engine would run while the app draws a modal.
        let (tx, rx) = std::sync::mpsc::channel();
        let mut input = Input::new();
        input.help_open = true;
        input.sync_pause(&tx);
        assert_eq!(drain(&rx), vec!["pause"]);
    }

    /// A fake snapshot body with the given handle and token, at the origin —
    /// the fixture pattern the pick and fuse tests run.
    fn body(id: EntityId, token: u32) -> EntitySnapshot {
        EntitySnapshot {
            id,
            shape: Shape::Circle { radius: 5.0 },
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            token,
            marker: false,
        }
    }

    #[test]
    fn the_successor_draw_never_lands_control_on_the_dragged_anchor() {
        // The repro: arm a fuse while the band is held, and the world holds
        // nothing but the exploding body and the anchor. The candidate set is
        // then exactly the anchor, and without the exclusion control lands on
        // the immovable dot for the rest of the hold — and the next Cmd+T
        // arms the dot, which reads as the anchor being "selected".
        let lit = EntityId { index: 0, generation: 1 };
        let anchor = EntityId { index: 1, generation: 1 };
        let spare = EntityId { index: 2, generation: 1 };
        let mut input = Input::new();
        input.pending_blasts = vec![PendingBlast { entity: lit, elapsed: 0.0 }];
        let lit_body = body(lit, 1);
        let anchor_body = body(anchor, 3);

        // The anchor is the only candidate left: excluding it leaves nothing
        // to hand control to, so the draw must answer `None`, every time.
        let ordered: Vec<&EntitySnapshot> = vec![&lit_body, &anchor_body];
        for _ in 0..64 {
            assert_eq!(input.draw_successor(&ordered, lit, Some(anchor)), None);
        }

        // With a real survivor beside the anchor, control goes to it and
        // never to the anchor, however the draw lands.
        let spare_body = body(spare, 4);
        let ordered: Vec<&EntitySnapshot> = vec![&lit_body, &anchor_body, &spare_body];
        for _ in 0..64 {
            let s = input.draw_successor(&ordered, lit, Some(anchor));
            assert_eq!(s, Some(spare), "only one survivor exists, so it must win");
        }
    }
}
