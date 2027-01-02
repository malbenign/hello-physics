//! Bodies, and the shape geometry that derives mass from them.

use crate::messages::Shape;
use macroquad::math::Vec2;

use super::{DENSITY, DAMPING, RESTITUTION};

/// A rigid body: a shape, a state, and the mass that shape implies.
/// Mass is derived, never chosen — the client picks the shape, the
/// engine decides how much it weighs.
#[derive(Clone, Copy)]
pub struct Body {
    pub shape: Shape,
    pub position: Vec2,
    pub velocity: Vec2,
    pub mass: f32,
    /// Immovable bodies have infinite mass: they ignore gravity and never
    /// yield to contacts, but still push OTHER bodies aside. Set by the
    /// client (hold-to-grow pins the body while held).
    pub immovable: bool,
    /// A marker body is present but inert: it collides with NOTHING — it
    /// neither yields to contacts nor pushes others aside — and the
    /// renderer draws nothing for it (the flag rides in snapshots). It
    /// still has a handle, echoes its token, and serves as a band
    /// endpoint: the stand-in for a point the app drags. Set at spawn;
    /// the engine never learns which gesture spawned it.
    pub marker: bool,
}

impl Body {
    pub fn new(shape: Shape, position: Vec2, velocity: Vec2) -> Self {
        Self { shape, position, velocity, mass: DENSITY * area(shape), immovable: false, marker: false }
    }

    /// Inverse mass: `0.0` for an immovable body (infinite mass), else
    /// `1 / mass`. The collision solver splits impulses and positional
    /// correction by this, so a zero here means "never moves, but still
    /// pushes the other body" — immovability falls out of the existing
    /// math with no special cases.
    pub fn inv_mass(&self) -> f32 {
        if self.immovable {
            0.0
        } else {
            1.0 / self.mass
        }
    }

    pub fn step(&mut self, accel: Vec2, dt: f32) {
        // Semi-implicit Euler: velocity first, then position.
        self.velocity += accel * dt;
        // Exponential velocity damping — bleeds off energy so a body
        // on a rubber band settles instead of oscillating forever.
        self.velocity *= (-DAMPING * dt).exp();
        self.position += self.velocity * dt;
    }

    /// Bounce off the edges of a (width x height) world, using the
    /// shape's footprint so a box rests ON the floor instead of
    /// sinking through it. `None` bounds (viewport not yet reported by
    /// the renderer) means no walls yet.
    pub fn bounce(&mut self, bounds: Option<(f32, f32)>) {
        let Some((w, h)) = bounds else { return };
        let half = half_extents(self.shape);

        if self.position.x < half.x {
            self.position.x = half.x;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        } else if self.position.x > w - half.x {
            self.position.x = w - half.x;
            self.velocity.x = -self.velocity.x * RESTITUTION;
        }
        if self.position.y < half.y {
            self.position.y = half.y;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        } else if self.position.y > h - half.y {
            self.position.y = h - half.y;
            self.velocity.y = -self.velocity.y * RESTITUTION;
        }
    }
}

/// Center-to-edge extent on each axis — a shape's footprint, which the
/// world bounds need to know.
pub fn half_extents(shape: Shape) -> Vec2 {
    match shape {
        Shape::Circle { radius } => Vec2::new(radius, radius),
        Shape::Box { half_extents } => half_extents,
    }
}

/// Area of a shape — the raw material of mass.
pub fn area(shape: Shape) -> f32 {
    match shape {
        Shape::Circle { radius } => std::f32::consts::PI * radius * radius,
        Shape::Box { half_extents } => 4.0 * half_extents.x * half_extents.y,
    }
}