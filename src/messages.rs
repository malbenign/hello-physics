//! The contract between engine and renderer.
//!
//! Everything that crosses the thread boundary lives here: both sides only
//! ever exchange these small value types — no shared mutable state, no
//! locks. Neither side "owns" this file; that's the point.

use macroquad::math::Vec2;

/// A name for one body in the engine's arena — not a pointer.
/// `index` picks a slot; `generation` is bumped when a slot is recycled,
/// so a stale handle fails to resolve instead of silently hitting the
/// slot's new occupant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntityId {
    pub index: u32,
    pub generation: u32,
}

/// The shape of a body. Two primitives, chosen so every collision pair
/// test stays short enough to read: a circle, and an AXIS-ALIGNED box.
/// Rotation is deliberately absent — an oriented box would drag in SAT
/// and contact manifolds, which is physics-library territory, not
/// hello-world territory.
///
/// `half_extents` is center-to-edge on each axis (screen coordinates:
/// y grows downward). Mass follows from the shape inside the engine:
/// the client chooses shape, never mass.
#[derive(Clone, Copy)]
pub enum Shape {
    Circle { radius: f32 },
    Box { half_extents: Vec2 },
}

/// One entity's observed state. The `id` is how the renderer addresses
/// this entity in commands; it is minted by the engine, never chosen by
/// the renderer.
#[derive(Clone, Copy)]
pub struct EntitySnapshot {
    pub id: EntityId,
    /// The shape this entity was spawned with — the renderer draws
    /// exactly what the engine simulated.
    pub shape: Shape,
    pub position: Vec2,
    pub velocity: Vec2,
    /// The client-chosen correlation label of the `Spawn` that created
    /// this entity, echoed back verbatim. The engine copies it, never
    /// reads it: it lets the renderer match "my request" to "your
    /// entity". NOT an address — commands are sent by `id`.
    pub token: u32,
    /// Whether this body is a MARKER: a stand-in for a point (the band
    /// anchor), not an obstacle. The engine collides it with nothing;
    /// the renderer draws nothing for it. It rides in the snapshot so
    /// the renderer can honour that without learning any gesture — the
    /// flag is engine state, and state crosses the boundary this way.
    pub marker: bool,
}

/// One end of a band: a body, plus where on that body the band attaches.
/// The world point of an endpoint is the body's `position` plus `offset`.
/// The offset is zero for the cursor gesture — the band holds the body's
/// center — and exists so a band can attach off-center without a new
/// command once bodies can rotate.
#[derive(Clone, Copy)]
pub struct Endpoint {
    pub entity: EntityId,
    pub offset: Vec2,
}

/// A band's material: how much slack it has, and how hard it pulls per
/// pixel of stretch. The engine owns the LAW that reads these numbers
/// (tension grows past the rest length, linearly plus cubically); the app
/// owns the NUMBERS, because they are a tuning artifact — trial and error
/// against the heaviest body — not a physics constant. The app never
/// computes a mass or a force from them; it only carries them across.
#[derive(Clone, Copy)]
pub struct BandSpec {
    /// Pixels of slack before the band pulls at all.
    pub rest_length: f32,
    /// Force per pixel of stretch — the Hooke term.
    pub k_linear: f32,
    /// Force per cubed pixel of stretch — the stiffening term.
    pub k_cubic: f32,
}

/// A band as observed: its two endpoints. The renderer draws the line
/// between the endpoints' INTERPOLATED positions, never from the live
/// cursor — one tick of lag, but honest. Bands die with an endpoint, so
/// every handle here resolves in the same snapshot's entity list.
#[derive(Clone, Copy)]
pub struct BandSnapshot {
    pub a: Endpoint,
    pub b: Endpoint,
}

/// The whole world, published engine -> renderer every tick. Full state,
/// not deltas: a dropped snapshot loses information but never correctness,
/// because the next one is complete. (`Clone`, not `Copy` — it owns a Vec.)
#[derive(Clone)]
pub struct Snapshot {
    pub entities: Vec<EntitySnapshot>,
    /// Every live band, published with the bodies it connects so the
    /// renderer can draw each line from exactly what the engine
    /// simulated — endpoints included, never the live cursor.
    pub bands: Vec<BandSnapshot>,
}

/// Commands sent renderer -> engine.
pub enum Command {
    /// Create a body of the given `shape`. The engine mints its
    /// `EntityId`; the handle arrives in the next snapshot's entity
    /// list — there is no reply channel, and one tick of latency is
    /// expected. `token` is a client-chosen correlation id, echoed
    /// back on the new entity's snapshot so the client can tell which
    /// entity its request produced; the engine never interprets it.
    ///
    /// `marker` flags the body as a MARKER at birth: a stand-in for a
    /// point, not an obstacle. A marker collides with nothing and the
    /// renderer draws nothing for it, but it keeps its handle, echoes its
    /// token, and serves as a band endpoint. The flag is set HERE rather
    /// than toggled by a later `Update`, so a marker never exists as a
    /// colliding, drawn body — not even for the tick before the app's
    /// first command lands on it.
    Spawn { position: Vec2, velocity: Vec2, shape: Shape, token: u32, marker: bool },
    /// Update one or more attributes of an existing entity. Every field
    /// is optional — the engine applies only what is present, so this is
    /// the general "reshape / retune a body" channel: shape today, other
    /// attributes tomorrow, without new command variants.
    ///
    /// An `entity` handle that is stale, dead, or unknown is silently
    /// dropped, exactly like every other command.
    Update {
        entity: EntityId,
        /// New geometry; mass is re-derived from it (same derivation as
        /// `Spawn`). `None` leaves the shape untouched.
        shape: Option<Shape>,
        /// When `Some(true)`, the body is IMMovable: infinite mass, so it
        /// neither falls under gravity nor yields to contacts — but it
        /// still pushes OTHER bodies aside. `Some(false)` releases it back
        /// into the simulation. `None` leaves the flag untouched. Used for
        /// hold-to-grow: pinned while held, released on release.
        immovable: Option<bool>,
        /// New position, applied as-is: the body is MOVED, its velocity is
        /// untouched. Immovable bodies (the dragged band anchor) are never
        /// integrated, so this is how the cursor drags them; for a movable
        /// body it reads as a teleport.
        position: Option<Vec2>,
    },
    /// Pull two bodies toward each other once they are further apart than
    /// the spec's rest length. A band is a RELATION, not a body: it lives
    /// beside the arena and is identified by its endpoint pair, so there is
    /// no band handle to mint or address. Attaching an already-banded pair
    /// replaces its spec (the same retune-channel philosophy as `Update`);
    /// a stale or unknown endpoint is silently dropped, like every command.
    ///
    /// The law is engine-side: the engine evaluates the tension per substep
    /// and splits it by each body's inverse mass, so an immovable endpoint
    /// (the dragged anchor) takes no kick without a special case.
    AttachBand { a: Endpoint, b: Endpoint, spec: BandSpec },
    /// Release the band between two bodies. Bands are identified by their
    /// endpoint pair — offsets are not part of identity — so a detach needs
    /// only the two handles. A pair that is not banded is a no-op.
    DetachBand { a: EntityId, b: EntityId },
    /// Push every live body AWAY from (or, when `away` is false, TOWARDS) a
    /// point in the world, with a kick that falls off as 1/distance and is
    /// divided by each body's own mass, so a light body flies and a heavy one
    /// is only shoved. This is a FIELD, not a gesture: it carries a position
    /// rather than a handle, so it can be aimed at empty space, at a body, or
    /// at a spot between bodies, and the same command serves a blast and a
    /// gravity well.
    ///
    /// The engine derives every direction from its own arena and owns the
    /// falloff and the mass division, because only it knows where bodies are
    /// and how much each weighs — mass never crosses the boundary, so the
    /// sender could not divide by it correctly even if it wanted to.
    ///
    /// `strength` is in impulse units; the kick a body takes is
    /// `strength / distance / mass`. Distances under `RADIAL_MIN_DISTANCE`
    /// are clamped so the falloff cannot run away, and a body sitting exactly
    /// on the origin takes no kick at all — there is no direction to push it.
    Radial { origin: Vec2, strength: f32, away: bool },
    /// Retire ONE body. Its slot goes dead and every band touching it
    /// dies with it, so the body can never be banded again — a command
    /// addressed to the stale handle is dropped, like every other
    /// command. A stale, dead, or unknown handle is silently ignored.
    ///
    /// Despawning leaves the slot in the arena for recycling; the next
    /// `Spawn` reuses it with a bumped generation, which is what keeps
    /// handles addressed to the despawned body from hitting its successor.
    Despawn { entity: EntityId },
    /// Retire EVERY body at once — the world is reset, not rebuilt one
    /// body at a time. One command because the intent is one thing ("start
    /// over"), and because a renderer that despawned in a loop could be
    /// interrupted halfway, leaving a world the user did not ask for.
    ///
    /// Slots stay in the arena, dead, and their generations are left
    /// alone, so handles published before the clear keep failing to
    /// resolve afterwards — the `Spawn` that recycles a slot bumps its
    /// generation, so a stale handle never addresses the successor.
    /// Bands live beside the arena and are retired with everything
    /// else; there is no other state to reset, gravity and bounds being
    /// constants.
    Clear,
    /// Window size, so the simulation knows its world bounds.
    Viewport { width: f32, height: f32 },
    /// Freeze or resume the simulation WITHOUT touching its state.
    ///
    /// A modal overlay — the clear prompt, the help list — stops the world
    /// from advancing, and this is how it says so. The engine keeps its
    /// arena, its handles, and its pacing; it simply stops stepping. Bodies
    /// are exactly where they were when the overlay opened, so closing it
    /// resumes the same world rather than a later one.
    ///
    /// Two commands rather than one `Paused { on: bool }` because the intent
    /// is a level, not an edge: several overlays can be reasons to pause at
    /// once (help over a prompt), and a boolean could not say which one let
    /// go. The engine latches the flag and ignores repeats, so a sender that
    /// resends `Pause` every frame is harmless — which is what lets the app
    /// statelessly assert "paused while any modal is up".
    ///
    /// Pausing does not suspend command handling: `Spawn`, `Clear`, and
    /// `Viewport` still apply, so a command sent during a pause takes effect
    /// and is visible the moment the world resumes. Only `step` is withheld.
    Pause,
    Resume,
    /// Window closing: shut the physics thread down.
    Quit,
}
