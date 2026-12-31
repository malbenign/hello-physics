//! The simulation side ("the engine").
//!
//! Owns all physics state and runs on its own thread at a fixed 60 Hz tick.
//! Bodies live in a generational arena (`World`); the renderer addresses
//! them only by the `EntityId` names published in snapshots. `Body`,
//! `Band`, the contact solver and the arena are deliberately private
//! to this module: nothing outside can touch the simulation except
//! through `messages`.

mod band;
mod body;
mod collision;
mod thread;
mod world;

pub use thread::spawn_physics;

/// Physics tick interval (60 Hz), shared with the renderer so it can render
/// one tick behind.
pub const TICK: std::time::Duration = std::time::Duration::from_nanos(1_000_000_000 / 60);

/// Mass per unit area. The client chooses a body's SHAPE; mass follows
/// from shape × density, so physics policy stays engine-side. Tuned so
/// spawn-sized bodies weigh about what the old flat `mass: 1.0` did —
/// thrust feel is close to unchanged.
pub const DENSITY: f32 = 0.01;

/// Fraction of speed kept when bouncing — walls and body-body contacts
/// alike.
pub const RESTITUTION: f32 = 0.3;

/// Velocity damping per second (exponential decay). Without it the
/// simulation is lossless: a body oscillating on a rubber band would
/// swing forever. This bleeds off energy so oscillations decay and the
/// body settles at its equilibrium point.
pub const DAMPING: f32 = 0.3;

/// Overlaps are corrected by `CORRECTION_PERCENT` of the depth beyond
/// `PENETRATION_SLOP` per tick. The slop keeps resting contacts from
/// jittering; the percentage keeps multi-body chains from overshooting.
pub const PENETRATION_SLOP: f32 = 0.01;
pub const CORRECTION_PERCENT: f32 = 0.8;

/// Closest a body may be to a radial's origin for the 1/d falloff. Clamping
/// rather than skipping means a body that lands almost exactly on the origin
/// takes the strongest kick the field can give instead of an infinite one.
/// Chosen as the gap between two touching spawn-sized bodies, which is the
/// smallest separation a real pair can have once contact resolution has had a
/// tick to push them apart. A body sitting EXACTLY on the origin still takes
/// nothing: there is no direction to normalize.
pub const RADIAL_MIN_DISTANCE: f32 = 10.0;

/// Furthest a band may stretch before its tension stops growing.
///
/// The tension law is cubic, so past some point it stops being a tuning
/// curve and becomes a launch: at the app's constants a 5000 px stretch
/// asks for ~1.1e8 force units, and one tick of that puts a body through
/// the world. The 8-substep cap cannot see it coming, because it is
/// computed from the velocity bodies ALREADY have, before this tick's
/// force lands — a band stretched by one large cursor jump divides by a
/// displacement of zero and returns a single substep for the full dt.
///
/// Clamping the stretch, rather than the force, keeps the law honest below
/// the cap: a body pulled to 3x its rest length still stiffens exactly as
/// before, and only the absurd region flattens out to a constant pull.
/// Chosen at 400 px, comfortably past the ~430 px the app's tuning needed
/// to lift the heaviest body from range, so no real gesture reaches it.
/// Same class of guard as `RADIAL_MIN_DISTANCE`: a limit on a quantity
/// that has none of its own, placed next to the law it protects.
pub const BAND_MAX_STRETCH: f32 = 400.0;
