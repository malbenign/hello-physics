//! The contract between engine and renderer.
//!
//! Everything that crosses the thread boundary lives here: both sides only
//! ever exchange these small `Copy` types — no shared mutable state, no
//! locks. Neither side "owns" this file; that's the point.

use macroquad::math::Vec2;

/// One published physics state, sent engine -> renderer every tick.
#[derive(Clone, Copy)]
pub struct Snapshot {
    pub position: Vec2,
    pub velocity: Vec2,
    pub force_active: bool,
    pub force_dir: Vec2, // normalized direction of the force, for the arrow
    pub force_mag: f32,
}

/// Commands sent renderer -> engine.
pub enum Command {
    /// Relight the timed force along `direction` (not necessarily
    /// normalized). SPACE sends the default vector; a mouse click aims
    /// at the cursor.
    ReThrust { direction: Vec2, magnitude: f32, duration: f32 },
    /// Window size, so the simulation knows its world bounds.
    Viewport { width: f32, height: f32 },
    /// Window closing: shut the physics thread down.
    Quit,
}
