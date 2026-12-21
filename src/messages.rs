//! The contract between engine and renderer.
//!
//! Everything that crosses the thread boundary lives here: both sides only
//! ever exchange these small value types — no shared mutable state, no
//! locks. Neither side "owns" this file; that's the point.

use macroquad::math::Vec2;

/// A name for one particle in the engine's arena — not a pointer.
/// `index` picks a slot; `generation` is bumped when a slot is recycled,
/// so a stale handle fails to resolve instead of silently hitting the
/// slot's new occupant.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct EntityId {
    pub index: u32,
    pub generation: u32,
}

/// One entity's observed state. The `id` is how the renderer addresses
/// this entity in commands; it is minted by the engine, never chosen by
/// the renderer.
#[derive(Clone, Copy)]
pub struct EntitySnapshot {
    pub id: EntityId,
    pub position: Vec2,
    pub velocity: Vec2,
    pub force_active: bool,
    pub force_dir: Vec2, // normalized direction of the force, for the arrow
    pub force_mag: f32,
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
    /// Create a particle. The engine mints its `EntityId`; the handle
    /// arrives in the next snapshot's entity list — there is no reply
    /// channel, and one tick of latency is expected. `token` is a
    /// client-chosen correlation id, echoed back on the new entity's
    /// snapshot so the client can tell which entity its request
    /// produced; the engine never interprets it.
    Spawn { position: Vec2, velocity: Vec2, token: u32 },
    /// Relight the timed force on ONE entity, along `direction` (not
    /// necessarily normalized). An `entity` handle that is stale, dead,
    /// or unknown is silently dropped by the engine.
    ApplyForce {
        entity: EntityId,
        direction: Vec2,
        magnitude: f32,
        duration: f32,
    },
    /// Window size, so the simulation knows its world bounds.
    Viewport { width: f32, height: f32 },
    /// Window closing: shut the physics thread down.
    Quit,
}
