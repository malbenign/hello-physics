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
    /// Window closing: shut the physics thread down.
    Quit,
}
