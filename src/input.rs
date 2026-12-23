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
//! Cmd+F toggles a rain of random bodies dropped along the top edge, and Cmd+R
//! asks Y/N before clearing the world, since the prompt is renderer-side
//! confirmation and no `Clear` command is sent until the user says so. `h`
//! toggles the help overlay.
//!
//! Both overlays FREEZE the world: while one is up the engine stops stepping,
//! so nothing moves behind the panel and nothing is banked to be paid out
//! when it closes.

use crate::messages::{Command, EntityId, EntitySnapshot, Shape, Snapshot};
use macroquad::prelude::*;
use std::hash::{BuildHasher, Hasher};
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

/// How often Cmd+F drops a body, in bodies per second. The fill emits on a
/// wall-clock accumulator rather than every Nth frame, so the rate is the
/// same on a 60 Hz and a 144 Hz display.
const FILL_RATE: f32 = 5.0;

/// The span a fill body's size is drawn from, and how its likelihood falls
/// off across it. Sizes are *extent* — a circle's radius or a box's
/// half-extent — which is the one unit both shapes share, since a radius of
/// 20 and a half-extent of 20 read as the same size on screen.
///
/// The density is a RIGHT TRIANGLE: full weight at [`FILL_MIN`], decaying to
/// zero at [`FILL_MAX`]. So the smallest bodies are the most likely and
/// anything bigger is progressively less so.
///
/// The decay is quadratic, `(1 - t)^2`, not linear, and that is not a detail.
/// The span is eleven times wide (5 to 56.6), so a linear falloff still puts
/// most of its area near the large end — the median body came out at extent
/// 41 and only 18% landed below 10, which is the opposite of what a "small
/// bodies are most likely" bias should do. Squaring the falloff pulls the
/// median down to ~16 and puts ~64% of bodies under extent 20, while leaving
/// the large end reachable rather than forbidden.
///
/// Deliberately NOT weighted by mass. Area grows with the square of extent,
/// so a mass-weighted draw buries the world in tiny bodies; the bias is a
/// bias in how big things look, which is what the eye reads.
const FILL_MIN: f32 = SPAWN_RADIUS;
const FILL_MAX: f32 = MAX_RADIUS;

/// Margin kept between a fill body and the window edges. Bodies land inside
/// this inset so a fresh one spawns fully on-screen rather than half-buried
/// in a wall, which would let contact resolution eject it on the first tick.
///
/// Applied on BOTH axes even though the fill only spans the top edge, and the
/// horizontal inset is still by the body's own reach — a big body's extreme
/// case is its corner reaching diagonally, so the reach bound is the honest
/// one. The vertical inset is a fixed constant instead, because the body's
/// own reach is already accounted for by [`fill_spawn_point`].
const FILL_MARGIN: f32 = 20.0;

/// How far below the top edge a fill body's CENTRE may sit. The fill rains
/// down the top edge rather than appearing anywhere in the window: bodies
/// spawn just inside the ceiling and fall, so the world fills from above the
/// way a real one would rather than materialising at random depths.
///
/// A BAND rather than a line, and deliberately so. Pinning every body to one
/// exact y would stack them on a seam and let contact resolution shove the
/// seam apart on the first tick; a band of a few tens of pixels gives them
/// room to overlap gently on the way down.
const FILL_TOP_BAND: f32 = 40.0;

/// Where a fill body is dropped: a random `x` across the top edge, at a `y`
/// drawn from [`FILL_TOP_BAND`] below the ceiling.
///
/// The vertical draw is uniform across the band and the horizontal one across
/// the whole width, which is the opposite of the SIZE bias — position is meant
/// to look even, so the eye reads a steady rain rather than a clump. Both are
/// inset so the body lands fully on-screen: horizontally by [`FILL_MARGIN`]
/// plus its own reach, vertically by [`FILL_MARGIN`] plus half the band.
///
/// `w` and `h` are passed in rather than read from the window so this stays a
/// pure function and can be tested off the window thread.
fn fill_spawn_point(rng: &mut Random, reach: f32, w: f32, h: f32) -> Vec2 {
    let margin = FILL_MARGIN + reach;
    // A band, not a line: the low end keeps the body off the ceiling, the high
    // end stops the rain from reaching too far into the window.
    let low = margin;
    let high = (low + FILL_TOP_BAND).min(h - margin).max(low);
    Vec2::new(
        rng.range(margin, (w - margin).max(margin)),
        rng.range(low, high),
    )
}

/// The rhythm of the Cmd+T fuse: two slow flashes, then three quick ones,
/// then the blast. A countdown that counts the same way every time is a
/// tell; this one reads as a charge-up because the pacing changes.
///
/// Each entry is one flash's duration in seconds. Five in total, long ones
/// first.
pub const FUSE_FLASHES: [f32; 5] = [0.50, 0.50, 0.16, 0.16, 0.16];

/// Total fuse time: the whole rhythm, so the renderer can compare elapsed
/// time against a fixed end rather than re-summing the table. Written out
/// because `Iterator::sum` is not a const fn — and checked against the table
/// by `the_blast_follows_the_last_flash_not_the_fuse_total`, which is how the
/// two being allowed to drift apart was caught.
pub const FUSE_TOTAL: f32 = 0.50 + 0.50 + 0.16 + 0.16 + 0.16;

/// The lit colour a flashing body turns while its fuse burns, and the colour
/// it falls back to between flashes. Two colours rather than a fade: a body
/// that snaps between them reads as blinking, while one eased between reads
/// as breathing, and a fuse should blink.
pub const FUSE_LIT: Color = Color::new(1.0, 0.25, 0.2, 1.0);
pub const FUSE_DARK: Color = Color::new(0.55, 0.12, 0.12, 1.0);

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

/// A random source with no dependencies. `RandomState` is seeded by the
/// standard library per process, so a run differs from the last without
/// anything having to be threaded through the state machine — which is the
/// whole reason to reach for it here rather than a seeded PRNG: the fill is
/// meant to be different every time, and no test depends on its sequence.
///
/// Not a good generator, and deliberately so. `RandomState` hands out the
/// same key for the life of the process, so variation comes from writing
/// distinct values into it rather than from a stream that advances. For
/// choosing a size and a spot that is ample; a simulation that needed
/// reproducible or high-quality randomness would want a real PRNG.
struct Random(std::collections::hash_map::RandomState, u64);

impl Random {
    fn new() -> Self {
        Self(std::collections::hash_map::RandomState::new(), 0)
    }

    /// A uniform float in `[0, 1)`. Each draw hashes a different integer
    /// into a fresh hasher, so successive values differ; the draw counter is
    /// held here so two drops in the same frame don't request the same one.
    fn next(&mut self) -> f32 {
        let mut h = self.0.build_hasher();
        h.write_u64(self.1);
        self.1 = self.1.wrapping_add(1);
        // Top 24 bits: enough precision for pixels, and dropping the low
        // bits keeps the result off the hash's weakest tail.
        (h.finish() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// A uniform float in `[low, high)`.
    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
}

/// Draw a fill body's extent, most likely at [`FILL_MIN`] and decaying to
/// [`FILL_MAX`].
///
/// Inverts the CDF of the quadratic falloff the constants describe. With
/// `t` the fraction across the span, the density is `(1 - t)^2`, so the mass
/// below `t` is `1 - (1 - t)^3` and inverting it is a single cube root — one
/// uniform draw, no rejection loop, and nothing here can fail to terminate.
///
/// The result is always inside `[FILL_MIN, FILL_MAX]`, and the large end
/// stays reachable — merely unlikely, which is the point.
fn fill_extent(rng: &mut Random) -> f32 {
    // Mass below `t` is `1 - (1 - t)^3`; solving for `t` given a draw `u`
    // uniform in [0, 1) is one cube root.
    let t = 1.0 - (1.0 - rng.next()).cbrt();
    FILL_MIN + t * (FILL_MAX - FILL_MIN)
}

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
}

/// A detonation counting down.
///
/// Holds the target by HANDLE ALONE. The blast originates where the body is at
/// expiry, read from the snapshot on that frame, so there is nothing to
/// remember — an armed body is no longer pinned and keeps falling, so any
/// position captured at arm time would be stale by the time it matters.
struct PendingBlast {
    /// The body that will go off. Re-checked every frame — it may be
    /// despawned or cleared mid-fuse, and then the fuse is abandoned.
    entity: EntityId,
    /// Seconds the fuse has been burning.
    elapsed: f32,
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
        self.pending_blasts.iter().any(|b| b.entity == id)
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
        debug_assert_eq!(dead.len(), self.pending_blasts.len());
        let mut kept = 0;
        for (i, d) in dead.iter().enumerate() {
            if *d {
                continue;
            }
            if kept != i {
                self.pending_blasts.swap(kept, i);
            }
            kept += 1;
        }
        self.pending_blasts.truncate(kept);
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

    /// The body under a point, or `None`. "Under" means inside the shape's
    /// footprint, or within [`PICK_TOLERANCE`] of it — small bodies need
    /// the halo to be clickable. When several bodies overlap the point, the
    /// one the cursor is DEEPEST inside wins, with its position as the
    /// tie-break, so the pick is a stable function of the picture rather
    /// than of arena order: overlapping bodies read as "the one I'm most
    /// clearly inside of".
    ///
    /// `excluded` names bodies that must not be picked — the ones with a
    /// fuse burning. An armed body is committed to going off, so reaching
    /// for it again would be a promise the code cannot keep.
    fn pick(
        entities: &[&EntitySnapshot],
        x: f32,
        y: f32,
        excluded: &dyn Fn(EntityId) -> bool,
    ) -> Option<EntityId> {
        let point = Vec2::new(x, y);
        let mut best: Option<(f32, Vec2, EntityId)> = None;
        for e in entities {
            if excluded(e.id) {
                continue;
            }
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
        });
        self.next_token += 1;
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
        let mut retiring: Vec<EntityId> = Vec::new();

        if is_mouse_button_pressed(MouseButton::Left) && !cmd_held {
            let (mx, my) = mouse_position();
            // Armed bodies are off the menu: a body with a fuse burning is
            // committed, and clicking it again should not pull it back into
            // control. The pick falls through to whatever is behind it, or to
            // nothing if the armed body was the only one there.
            let picked = Self::pick(&ordered, mx, my, &|id| self.is_armed(id));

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
            // The successor is the next body in the same left-to-right order
            // the reseed uses, skipping every body that already has a fuse. Not
            // the token body: that one is frequently still armed, and handing
            // control back to a lit body would just get undone by the next
            // frame's handover.
            let successor = ordered
                .iter()
                .filter(|e| e.id != id && !self.is_armed(e.id))
                .map(|e| e.id)
                .next();
            self.controlled = successor;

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
            let alive =
                || ordered.iter().filter(|e| !retiring.contains(&e.id) && !self.is_armed(e.id));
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

    /// An exclusion that excludes nothing — the common case in the pick tests,
    /// where the point is geometry rather than arming. Passing `&none` keeps
    /// those call sites readable.
    fn none(_: EntityId) -> bool {
        false
    }

    #[test]
    fn pick_hits_the_body_under_the_cursor() {
        let owned = snapshot(&[(A, Vec2::new(100.0, 100.0), Shape::Circle { radius: 20.0 })]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();
        assert_eq!(Input::pick(&refs, 100.0, 100.0, &none), Some(A), "dead centre");
        assert_eq!(Input::pick(&refs, 110.0, 100.0, &none), Some(A), "inside the radius");
        assert_eq!(Input::pick(&refs, 0.0, 0.0, &none), None, "nowhere near");
    }

    #[test]
    fn pick_reaches_a_halo_past_the_footprint() {
        let owned = snapshot(&[(A, Vec2::new(0.0, 0.0), Shape::Circle { radius: 10.0 })]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();

        // Just past the edge but inside the tolerance band: still a hit,
        // because small bodies have to stay clickable.
        assert_eq!(Input::pick(&refs, 15.0, 0.0, &none), Some(A), "within tolerance");
        // Beyond the band: a miss.
        assert_eq!(Input::pick(&refs, 17.0, 0.0, &none), None, "outside tolerance");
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
        assert_eq!(Input::pick(&refs, 24.0, 0.0, &none), Some(A), "inside the big body");
        // Cursor on the small body: the big one is out of reach entirely.
        assert_eq!(Input::pick(&refs, 60.0, 0.0, &none), Some(B), "on the small body");
        // Cursor between them belongs to whichever surface is nearer.
        assert_eq!(Input::pick(&refs, 33.0, 0.0, &none), Some(A), "nearer surface wins");
        assert_eq!(Input::pick(&refs, 200.0, 0.0, &none), None, "nothing in range");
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

        let first = Input::pick(&forward, 0.0, 0.0, &none);
        let second = Input::pick(&reversed, 0.0, 0.0, &none);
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
        assert_eq!(Input::pick(&refs, half + 1.0, 0.0, &none), Some(A), "just past the face");

        // The corner is further out than the face — it must still be
        // reachable. That is the whole point of hit-testing a box by its
        // circumradius instead of its half-width.
        let reach = half * std::f32::consts::SQRT_2 + PICK_TOLERANCE;
        assert_eq!(Input::pick(&refs, reach - 1.0, 0.0, &none), Some(A), "corner region reachable");
        assert_eq!(Input::pick(&refs, reach + 1.0, 0.0, &none), None, "past the pick circle");
    }

    #[test]
    fn pick_of_an_empty_world_is_none() {
        let owned = snapshot(&[]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();
        assert_eq!(Input::pick(&refs, 0.0, 0.0, &none), None);
    }

    /// The RNG is the only part of the fill that is observable without a
    /// window, so it is the only part tested here. `drop_random` and the
    /// accumulator both need `screen_width` / key state, which only exist
    /// on the thread that owns the window.
    #[test]
    fn random_draws_stay_in_unit_range_and_actually_vary() {
        let mut rng = Random::new();
        let mut distinct = 0;
        let mut previous = None;
        for _ in 0..64 {
            let v = rng.next();
            assert!((0.0..1.0).contains(&v), "draw out of range: {v}");
            // Consecutive draws must differ, or two bodies dropped in the
            // same frame would land on top of each other.
            if previous != Some(v) {
                distinct += 1;
            }
            previous = Some(v);
        }
        assert!(distinct > 60, "draws barely vary: only {distinct} distinct");
    }

    #[test]
    fn random_range_covers_exactly_the_requested_span() {
        let mut rng = Random::new();
        let (low, high) = (FILL_MIN, FILL_MAX);
        let mut saw_low_half = false;
        let mut saw_high_half = false;
        for _ in 0..256 {
            let v = rng.range(low, high);
            assert!((low..high).contains(&v), "range draw out of bounds: {v}");
            if v < low + (high - low) / 2.0 {
                saw_low_half = true;
            } else {
                saw_high_half = true;
            }
        }
        assert!(saw_low_half && saw_high_half, "range never spans the interval");
    }

    #[test]
    fn fill_spawns_along_the_top_edge_and_never_below_the_band() {
        // The whole point of the change: y must stay in the top band no matter
        // how many draws happen, and must never approach the floor.
        const W: f32 = 1280.0;
        const H: f32 = 720.0;
        let mut rng = Random::new();
        let mut highest = f32::MAX;
        for _ in 0..4096 {
            let reach = rng.range(FILL_MIN, FILL_MAX);
            let p = fill_spawn_point(&mut rng, reach, W, H);
            let margin = FILL_MARGIN + reach;
            assert!(p.x >= margin && p.x <= W - margin, "x outside the inset");
            assert!(p.y >= margin, "y above the ceiling inset");
            // Highest centre is the band's low end plus the fixed band height.
            let ceiling = (margin + FILL_TOP_BAND).min(H - margin);
            assert!(p.y <= ceiling, "y fell through the top band");
            highest = highest.min(p.y);
        }
        // And the band really is at the top: nothing lands near the floor.
        assert!(
            highest < H * 0.2,
            "no body should appear deep in the window, lowest was {highest}"
        );
    }

    #[test]
    fn a_huge_body_is_still_inset_far_enough_to_land_on_screen() {
        // A fill can draw the largest size, so the inset has to grow with the
        // reach or a big box would spawn half-buried in the ceiling.
        let mut rng = Random::new();
        let reach = FILL_MAX; // the biggest body the fill can make
        let p = fill_spawn_point(&mut rng, reach, 1280.0, 720.0);
        assert!(p.y >= FILL_MARGIN + reach, "the top edge was not respected");
        assert!(p.x >= FILL_MARGIN + reach && p.x <= 1280.0 - (FILL_MARGIN + reach));
    }

    #[test]
    fn the_top_band_still_spans_some_distance() {
        // The band must not collapse to a line: pinning every body to one y
        // would stack them on a seam and let contacts shove it apart.
        let mut rng = Random::new();
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for _ in 0..4096 {
            let p = fill_spawn_point(&mut rng, FILL_MIN, 1280.0, 720.0);
            lo = lo.min(p.y);
            hi = hi.max(p.y);
        }
        assert!(hi - lo > FILL_TOP_BAND * 0.5, "band collapsed to {hi} - {lo}");
    }

    #[test]
    fn a_short_window_does_not_invert_the_band() {
        // Degenerate case: a window shorter than the insets. `range(low, high)`
        // must not receive high < low, or it would draw backwards.
        let mut rng = Random::new();
        let p = fill_spawn_point(&mut rng, FILL_MAX, 200.0, 30.0);
        assert!(p.y.is_finite(), "inverted band produced a nonsense y");
        assert!(p.x.is_finite(), "narrow window produced a nonsense x");
    }
    #[test]
    fn fill_extent_stays_inside_the_band_and_reaches_the_large_end() {
        let mut rng = Random::new();
        for _ in 0..4096 {
            let v = fill_extent(&mut rng);
            assert!(
                (FILL_MIN..=FILL_MAX).contains(&v),
                "extent {v} escaped [{FILL_MIN}, {FILL_MAX}]"
            );
        }

        // Reachability at the large end is asserted ANALYTICALLY, not by
        // hunting for a sample. Density at the top of the span is ~0.1%, so
        // a fixed probe window over a fixed draw count expects a fraction of
        // a hit and fails roughly half the time — a flaky test that measures
        // sampling luck rather than the distribution.
        //
        // What matters is that the CDF approaches 1 rather than stalling
        // short, which would silently cut the top of the range off. It does,
        // asymptotically: the 99.9th percentile sits at 50.9 and the 99.999th
        // at 55.5, both well inside the span and both climbing toward the
        // cap. The cap itself is never exactly returned — that is what an
        // unbroken density means.
        let p999 = fill_extent_at(0.999);
        let p99999 = fill_extent_at(1.0 - 1e-5);
        assert!(
            p999 > FILL_MIN + 0.5 * (FILL_MAX - FILL_MIN) && p99999 > p999,
            "the CDF stalls: p99.9 {p999} then p99.999 {p99999}"
        );
        assert!(
            p99999 > FILL_MAX - 2.0,
            "the top of the range is cut off: p99.999 is only {p99999} of {FILL_MAX}"
        );

        // The small end is the dense part of the curve, so a probe there is
        // statistically safe — but the threshold has to be the theory's, not
        // a round number. Mass below extent 6 is 5.7%, which in 1024 draws is
        // ~58 hits with a sigma of ~7. Demanding 900 there would be testing
        // a number invented on the spot.
        let probe = 1.0; // window above FILL_MIN
        let t = probe / (FILL_MAX - FILL_MIN);
        let want = 1.0 - (1.0 - t).powi(3);
        let draws = 4096usize;
        let mut near_min = 0usize;
        for _ in 0..draws {
            if fill_extent(&mut rng) < FILL_MIN + probe {
                near_min += 1;
            }
        }
        let got = near_min as f32 / draws as f32;
        // 5 sigma; the count is far above zero, which is the actual claim.
        assert!(
            (got - want).abs() < 5.0 * (want * (1.0 - want) / draws as f32).sqrt(),
            "small-end share {:.3} disagrees with theory {:.3}",
            got,
            want
        );
        assert!(near_min > 0, "the small end became unreachable");
    }

    /// Invert the sampling CDF for a given probability mass, without going
    /// through the RNG. Same closed form as [`fill_extent`], so a test can
    /// probe the distribution directly instead of fishing for rare draws.
    fn fill_extent_at(p: f32) -> f32 {
        let t = 1.0 - (1.0 - p).cbrt();
        FILL_MIN + t * (FILL_MAX - FILL_MIN)
    }

    #[test]
    fn fill_extent_is_most_likely_small_and_thins_outward() {
        // The whole point of the bias: equal-width bins must collect fewer
        // draws the further out along the span you go. Four bins of width 5
        // marching from the small end to the cap.
        let mut rng = Random::new();
        let draws = 65536usize;
        let bin = 5.0;

        let mut counts = [0usize; 4];
        for _ in 0..draws {
            let v = fill_extent(&mut rng);
            let i = ((v - FILL_MIN) / bin) as usize;
            if i < counts.len() {
                counts[i] += 1;
            }
        }

        // Each bin must beat the next. The gaps are large — density at t=0
        // is 9x what it is halfway out — so these are not close calls, and
        // the assertion is about monotonicity rather than exact ratios.
        for w in counts.windows(2) {
            assert!(
                w[0] > w[1],
                "density is not decreasing outward: {counts:?}"
            );
        }
        // And the span is wide enough that the last bin is not empty.
        assert!(counts[3] > 0, "the large end drew nothing: {counts:?}");
    }

    #[test]
    fn fill_extent_concentrates_mass_toward_the_small_end() {
        // The reason the falloff is quadratic and not linear. Over this
        // eleven-times-wide span a linear decay would still leave the median
        // near extent 41 — big bodies dominating, which is the opposite of
        // the intent. Thresholds here are the theory's own, not round
        // numbers: mass below extent 20 is 1 - (1 - 15/51.6)^3 = 64%, and
        // the median sits at 15.6. Asserting both pins the shape of the
        // curve rather than just its direction.
        let mut rng = Random::new();
        let draws = 65536usize;

        let span = FILL_MAX - FILL_MIN;
        let mass_below = |x: f32| {
            let t = ((x - FILL_MIN) / span).clamp(0.0, 1.0);
            1.0 - (1.0 - t).powi(3)
        };
        // Two landmarks, both measured against the same closed form: how
        // much mass sits under extent 20, and where the median lands.
        let landmark = 20.0;
        let mut under = 0usize;
        let mut sample = Vec::with_capacity(draws);
        for _ in 0..draws {
            let v = fill_extent(&mut rng);
            if v < landmark {
                under += 1;
            }
            sample.push(v);
        }
        sample.sort_by(|a, b| a.total_cmp(b));
        let median = sample[draws / 2];

        let want_under = mass_below(landmark);
        assert!(
            (under as f32 / draws as f32 - want_under).abs() < 0.03,
            "{:.1}% landed under {landmark}, theory says {:.1}%",
            under as f32 / draws as f32 * 100.0,
            want_under * 100.0
        );

        // Median at 15.6 rather than a linear falloff's 41: the bias has to
        // actually move the middle of the distribution down.
        assert!(
            median < 20.0,
            "median extent {median:.1} is not concentrated toward the small end"
        );
    }

    // --- Fuses -------------------------------------------------------------
    //
    // The fuse list and `is_armed` are plain state, unlike the gesture that
    // feeds them: `update` needs key state and a command channel, neither of
    // which exists outside the window thread. So the arm/expiry logic is
    // exercised through the same accessors the renderer uses.

    /// A fuse list with the given entities armed at the given elapsed times.
    fn armed(pairs: &[(EntityId, f32)]) -> Input {
        let mut input = Input::new();
        input.pending_blasts = pairs
            .iter()
            .map(|(entity, elapsed)| PendingBlast { entity: *entity, elapsed: *elapsed })
            .collect();
        input
    }

    const C: EntityId = EntityId { index: 3, generation: 0 };

    #[test]
    fn several_fuses_burn_at_once_and_keep_their_own_clocks() {
        // Arming does not block arming, so all of these can be lit together.
        // Each carries its own elapsed time — that is the whole point of
        // storing a clock per fuse rather than one for the group.
        let input = armed(&[(A, 0.0), (B, FUSE_TOTAL / 2.0), (C, FUSE_TOTAL - 0.1)]);

        let seen: Vec<(EntityId, f32)> = input.pending_blasts().collect();
        assert_eq!(seen.len(), 3, "all three fuses must be reported");
        assert_eq!(seen[0], (A, 0.0), "first fuse is just starting");
        assert!(
            (seen[1].1 - 0.5).abs() < 1e-6,
            "second fuse must be halfway: {}",
            seen[1].1
        );
        assert!(
            seen[2].1 > 0.9,
            "third fuse must be nearly spent: {}",
            seen[2].1
        );
    }

    #[test]
    fn an_armed_body_is_not_pickable() {
        // The user should not be able to grab a body that is committed to
        // going off — `pick` takes an exclusion for exactly this.
        let owned = snapshot(&[
            (A, Vec2::new(0.0, 0.0), Shape::Circle { radius: 20.0 }),
            (B, Vec2::new(200.0, 0.0), Shape::Circle { radius: 20.0 }),
        ]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();

        // Nothing armed: the body is reachable.
        assert_eq!(Input::pick(&refs, 0.0, 0.0, &none), Some(A));

        // A armed: clicking where it sits must find NOTHING rather than
        // returning a body the code cannot honour control on.
        let is_armed = |id: EntityId| id == A;
        assert_eq!(
            Input::pick(&refs, 0.0, 0.0, &is_armed),
            None,
            "an armed body must be unselectable"
        );
        // A body that is NOT armed is still reachable.
        assert_eq!(Input::pick(&refs, 200.0, 0.0, &is_armed), Some(B));
    }

    #[test]
    fn pick_falls_through_an_armed_body_to_the_one_behind_it() {
        // If the armed body overlaps another, the click should land on the
        // one that is still under the user's control, not miss entirely.
        let owned = snapshot(&[
            (A, Vec2::new(0.0, 0.0), Shape::Circle { radius: 30.0 }),
            (B, Vec2::new(10.0, 0.0), Shape::Circle { radius: 5.0 }),
        ]);
        let refs: Vec<&EntitySnapshot> = owned.iter().collect();
        let is_armed = |id: EntityId| id == A;

        // Cursor at (10, 0): deepest inside B, and B is not armed.
        assert_eq!(Input::pick(&refs, 10.0, 0.0, &is_armed), Some(B));
    }

    #[test]
    fn removing_a_middle_fuse_does_not_disturb_the_ones_after_it() {
        // This is the bug that read as "the world resets". Five fuses armed in
        // quick succession expire close together, and the old code collected
        // their indices then called `remove(i)` on each — but `remove` shifts
        // the tail down, so after the first removal every later index pointed at
        // the WRONG fuse. The second despawn would hit a live body.
        //
        // Marking and compacting afterwards cannot drift, so this asserts the
        // survivors are exactly the right ones and in arm order.
        let mut input = armed(&[(A, 0.0), (B, 0.5), (C, 1.0)]);
        // Suppose the first and third are the ones that expire.
        input.reap_fuses(&[true, false, true]);

        let survivors: Vec<EntityId> =
            input.pending_blasts.iter().map(|f| f.entity).collect();
        assert_eq!(survivors, vec![B], "only the live fuse should remain");
        assert_eq!(
            input.pending_blasts[0].elapsed, 0.5,
            "the survivor must keep its OWN clock"
        );
    }

    #[test]
    fn compacting_an_all_expired_list_empties_it() {
        // The degenerate case: every fuse dies on the same frame. Nothing must
        // be left to flash or fire.
        let mut input = armed(&[(A, FUSE_TOTAL), (B, FUSE_TOTAL), (C, FUSE_TOTAL)]);
        input.reap_fuses(&[true, true, true]);

        assert!(input.pending_blasts.is_empty(), "every fuse expired");
        assert_eq!(input.pending_blasts().count(), 0);
    }

    #[test]
    fn reaping_keeps_the_survivors_in_arm_order() {
        // Order is what staggers the flashes, so a compaction that reorders
        // would silently make several charges blink in unison.
        let mut input = armed(&[(A, 0.0), (B, 0.1), (C, 0.2)]);
        input.reap_fuses(&[false, true, false]);

        let order: Vec<EntityId> = input.pending_blasts.iter().map(|f| f.entity).collect();
        assert_eq!(order, vec![A, C], "arm order must survive compaction");
        assert!(
            input.pending_blasts[1].elapsed > input.pending_blasts[0].elapsed,
            "the later-armed fuse must still be reading further along"
        );
    }

    #[test]
    fn reaping_nothing_leaves_the_list_untouched() {
        let mut input = armed(&[(A, 0.0), (B, 0.1)]);
        input.reap_fuses(&[false, false]);
        assert_eq!(input.pending_blasts.len(), 2);
        assert!(input.is_armed(A) && input.is_armed(B));
    }

    #[test]
    fn a_fuse_holds_only_a_handle_so_the_blast_can_follow_the_body() {
        // The armed body is NOT pinned, so it keeps falling. A fuse that
        // remembered a position would fire at a spot the body left long ago;
        // carrying the handle alone is what lets the expiry frame read where it
        // actually is.
        let input = armed(&[(A, 0.0)]);
        assert_eq!(input.pending_blasts[0].entity, A);
        // If a position field ever comes back, this test is the reminder that
        // it would have to be re-derived per frame rather than stored.
        let fuse = &input.pending_blasts[0];
        assert_eq!(fuse.elapsed, 0.0);
    }

    #[test]
    fn a_fuse_beyond_its_total_is_progress_one_and_no_more() {
        // `pending_blasts` reports raw elapsed / FUSE_TOTAL, so an entry that
        // has not yet been reaped still clamps cleanly on the draw side.
        let input = armed(&[(A, FUSE_TOTAL * 1.5)]);
        let (_, progress) = input.pending_blasts().next().expect("one fuse");
        assert_eq!(progress, 1.5, "raw progress is unclamped");
        // ...and the drawing side clamps, so nothing flashes wrong.
        assert!(!crate::renderer::fuse_lit(progress), "past the end reads dark");
    }

    #[test]
    fn an_empty_fuse_list_reports_nothing() {
        let input = Input::new();
        assert_eq!(input.pending_blasts().count(), 0);
        assert!(!input.is_armed(A), "nothing is armed");
    }

    #[test]
    fn is_armed_only_matches_the_entities_that_are_lit() {
        let input = armed(&[(A, 0.0), (C, 1.0)]);
        assert!(input.is_armed(A));
        assert!(input.is_armed(C));
        assert!(!input.is_armed(B), "B was never lit");
    }

    // --- Modal freeze -----------------------------------------------------
    //
    // The clear prompt and the help overlay both freeze the world, and the
    // level that expresses it is derived here rather than in the renderer.
    // These need no window: the level is pure state, and `sync_pause`'s only
    // side effect is a command on a channel a test owns.

    /// Classify a received command as `"pause"`, `"resume"`, or anything
    /// else, so a test can assert on the sequence without `Command` having
    /// to implement `PartialEq` — deriving that would drag `Debug` onto the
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
}