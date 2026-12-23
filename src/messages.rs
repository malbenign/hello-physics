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
    /// Whether a timed force is currently acting on this body. The
    /// renderer draws the band toward the cursor itself, so it needs only
    /// this flag, not the force's direction or magnitude.
    pub force_active: bool,
    /// The client-chosen correlation label of the `Spawn` that created
    /// this entity, echoed back verbatim. The engine copies it, never
    /// reads it: it lets the renderer match "my request" to "your
    /// entity". NOT an address — commands are sent by `id`.
    pub token: u32,
}

/// The whole world, published engine -> renderer every tick. Full state,
/// not deltas: a dropped snapshot loses information but never correctness,
/// because the next one is complete. (`Clone`, not `Copy` — it owns a Vec.)
#[derive(Clone)]
pub struct Snapshot {
    pub entities: Vec<EntitySnapshot>,
}

/// Commands sent renderer -> engine.
pub enum Command {
    /// Create a body of the given `shape`. The engine mints its
    /// `EntityId`; the handle arrives in the next snapshot's entity
    /// list — there is no reply channel, and one tick of latency is
    /// expected. `token` is a client-chosen correlation id, echoed
    /// back on the new entity's snapshot so the client can tell which
    /// entity its request produced; the engine never interprets it.
    Spawn { position: Vec2, velocity: Vec2, shape: Shape, token: u32 },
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
    },
    /// Relight the timed force on ONE entity, along `direction` (not
    /// necessarily normalized). An `entity` handle that is stale, dead,
    /// or unknown is silently dropped by the engine.
    ApplyForce {
        entity: EntityId,
        direction: Vec2,
        magnitude: f32,
        duration: f32,
    },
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
    /// Retire ONE body. Its slot goes dead and its timed force (if any)
    /// dies with it, so the body can never be lit again — an `ApplyForce`
    /// addressed to the stale handle is dropped, like every other command.
    /// A stale, dead, or unknown handle is silently ignored.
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
    /// Slots stay in the arena but their generations are bumped, so
    /// handles published before the clear keep failing to resolve
    /// afterwards instead of addressing a successor. There is no other
    /// state to reset: gravity and bounds are constants, and a force
    /// lives on its slot.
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
