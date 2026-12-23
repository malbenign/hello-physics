//! Bodies, forces, and the shape geometry that derives mass from them.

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
}

impl Body {
    pub fn new(shape: Shape, position: Vec2, velocity: Vec2) -> Self {
        Self { shape, position, velocity, mass: DENSITY * area(shape), immovable: false }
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

/// A constant force that acts for a fixed duration (a "rocket burn").
#[derive(Clone, Copy)]
pub struct TimedForce {
    pub direction: Vec2, // not necessarily normalized
    pub magnitude: f32,  // force units
    pub duration: f32,   // seconds it will act
    pub elapsed: f32,    // how long it has acted so far
}

impl TimedForce {
    pub fn active(&self) -> bool {
        self.elapsed < self.duration
    }

    /// F = m * a, so a = F / m along the force direction.
    pub fn acceleration(&self, mass: f32) -> Vec2 {
        self.direction.normalize_or_zero() * (self.magnitude / mass)
    }

    /// A force that will never fire. Fresh slots start inert.
    pub fn inert() -> Self {
        Self { direction: Vec2::ZERO, magnitude: 0.0, duration: 0.0, elapsed: 0.0 }
    }
}