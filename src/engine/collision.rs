//! Narrowphase collision detection for the two shape primitives.

use crate::messages::Shape;
use macroquad::math::Vec2;

/// A touching pair of shapes: unit normal pointing from the first body
/// to the second, and how deep they overlap.
pub struct Contact {
    pub normal: Vec2,
    pub depth: f32,
}

/// Narrowphase for the two shapes the contract allows — three pair
/// types, each short enough to read in one sitting. The normal always
/// points from `a` to `b`.
pub fn collide_pair(a: Shape, pa: Vec2, b: Shape, pb: Vec2) -> Option<Contact> {
    match (a, b) {
        (Shape::Circle { radius: ra }, Shape::Circle { radius: rb }) => {
            let delta = pb - pa;
            let radii = ra + rb;
            let d2 = delta.length_squared();
            if d2 >= radii * radii {
                return None;
            }
            let d = d2.sqrt();
            // Perfectly concentric (possible when a spawn lands inside
            // another body): any axis will do — pick one and push apart.
            let normal = if d > 1e-6 { delta / d } else { Vec2::X };
            Some(Contact { normal, depth: radii - d })
        }
        (Shape::Circle { radius }, Shape::Box { half_extents }) => {
            // The helper points box -> circle; the convention is a -> b.
            let (n, depth) = circle_box(pa, radius, pb, half_extents)?;
            Some(Contact { normal: -n, depth })
        }
        (Shape::Box { half_extents }, Shape::Circle { radius }) => {
            let (n, depth) = circle_box(pb, radius, pa, half_extents)?;
            Some(Contact { normal: n, depth })
        }
        (Shape::Box { half_extents: ha }, Shape::Box { half_extents: hb }) => {
            // Axis-aligned box-box: overlap on each axis; the shallower
            // axis is the way out.
            let ox = ha.x + hb.x - (pb.x - pa.x).abs();
            let oy = ha.y + hb.y - (pb.y - pa.y).abs();
            if ox <= 0.0 || oy <= 0.0 {
                return None;
            }
            let (normal, depth) = if ox < oy {
                (Vec2::new(if pb.x >= pa.x { 1.0 } else { -1.0 }, 0.0), ox)
            } else {
                (Vec2::new(0.0, if pb.y >= pa.y { 1.0 } else { -1.0 }), oy)
            };
            Some(Contact { normal, depth })
        }
    }
}

/// Closest-point test for circle-vs-box: normal FROM the box TO the
/// circle, plus the overlap depth. If the circle's center is inside the
/// box (a spawn that landed within one), the minimum translation is out
/// through the nearest face.
fn circle_box(circle_pos: Vec2, radius: f32, box_pos: Vec2, half: Vec2) -> Option<(Vec2, f32)> {
    let rel = circle_pos - box_pos; // box center -> circle center
    let closest = Vec2::new(rel.x.clamp(-half.x, half.x), rel.y.clamp(-half.y, half.y));
    let delta = rel - closest; // closest point on the box -> circle center
    let d2 = delta.length_squared();
    if d2 > radius * radius {
        return None;
    }
    if d2 > 1e-12 {
        let d = d2.sqrt();
        return Some((delta / d, radius - d));
    }
    // Center inside the box: exit through the nearest face.
    let dx = half.x - rel.x.abs();
    let dy = half.y - rel.y.abs();
    if dx < dy {
        let sx = if rel.x >= 0.0 { 1.0 } else { -1.0 };
        Some((Vec2::new(sx, 0.0), dx + radius))
    } else {
        let sy = if rel.y >= 0.0 { 1.0 } else { -1.0 };
        Some((Vec2::new(0.0, sy), dy + radius))
    }
}