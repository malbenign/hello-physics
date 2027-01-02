//! Picking: finding the body under a cursor position.

use crate::messages::{EntityId, EntitySnapshot, Shape};
use macroquad::prelude::*;

/// How close a click may be to a body and still count as hitting it, in
/// pixels. Bodies are only ~10 px across, so exact containment makes them
/// fiddly to click; a small halo means a near-miss still selects (or
/// retires) the body you were pointing at. It does not stack between
/// overlapping bodies — the topmost hit wins.
pub(crate) const PICK_TOLERANCE: f32 = 6.0;

/// How far a shape's footprint reaches from its center, as a single
/// radius. Circles are exact; a box uses its circumradius (corner), which
/// over-reaches on the axes but keeps the pick one uniform, shape-agnostic
/// comparison.
pub fn pick_reach(shape: Shape) -> f32 {
    match shape {
        Shape::Circle { radius } => radius,
        Shape::Box { half_extents } => half_extents.length(),
    }
}

/// The body under a point, or `None`.
///
/// Marker bodies are never pickable: the renderer draws nothing for them,
/// and a point you cannot see is not a body you can click. The skip is
/// structural and lives HERE, so no call site can forget it — the
/// exclusion callback carries the caller's POLICY (armed bodies, retiring
/// bodies), while the marker rule rides on the snapshot itself. That also
/// covers a doomed anchor, whose handle no site knows on the frame it
/// appears.
pub fn pick(
    entities: &[&EntitySnapshot],
    x: f32,
    y: f32,
    excluded: &dyn Fn(EntityId) -> bool,
) -> Option<EntityId> {
    let point = Vec2::new(x, y);
    let mut best: Option<(f32, Vec2, EntityId)> = None;
    for e in entities {
        if e.marker || excluded(e.id) {
            continue;
        }
        let d = (point - e.position).length() - pick_reach(e.shape);
        let hit = d <= PICK_TOLERANCE;
        let better = match best {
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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::{EntityId, EntitySnapshot, Shape};
    use macroquad::math::Vec2;

    fn snapshot(entities: &[(EntityId, Vec2, Shape)]) -> Vec<EntitySnapshot> {
        entities.iter().map(|(id, pos, shape)| EntitySnapshot {
            id: *id, shape: *shape, position: *pos, velocity: Vec2::ZERO, token: 0, marker: false,
        }).collect()
    }

    fn none(_: EntityId) -> bool { false }

    #[test]
    fn pick_hits_the_body_under_the_cursor() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let shapes = [Shape::Circle { radius: 5.0 }; 2];
        let entities = snapshot(&[
            (a, Vec2::new(10.0, 10.0), shapes[0]),
            (b, Vec2::new(200.0, 50.0), shapes[1]),
        ]);
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 12.0, 11.0, &none), Some(a));
        assert_eq!(pick(&refs, 200.0, 52.0, &none), Some(b));
    }

    #[test]
    fn pick_reaches_a_halo_past_the_footprint() {
        let a = EntityId { index: 0, generation: 1 };
        let shapes = [Shape::Circle { radius: 5.0 }; 1];
        let entities = snapshot(&[(a, Vec2::new(100.0, 100.0), shapes[0])]);
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 100.0, 100.0 + 5.0 + 4.0, &none), Some(a));
        assert_eq!(pick(&refs, 100.0, 100.0 + 5.0 + 10.0, &none), None);
    }

    #[test]
    fn pick_prefers_the_body_youre_most_inside_of() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let shapes = [Shape::Circle { radius: 20.0 }; 2];
        let entities = snapshot(&[
            (a, Vec2::new(100.0, 100.0), shapes[0]),
            (b, Vec2::new(105.0, 100.0), shapes[1]),
        ]);
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 104.0, 100.0, &none), Some(b));
    }

    #[test]
    fn pick_is_stable_when_bodies_overlap() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let shapes = [Shape::Circle { radius: 10.0 }; 2];
        let entities = snapshot(&[
            (a, Vec2::new(100.0, 100.0), shapes[0]),
            (b, Vec2::new(100.0, 100.0), shapes[1]),
        ]);
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 100.0, 100.0, &none), Some(a));
    }

    #[test]
    fn pick_reaches_a_box_by_its_circumradius() {
        let b = EntityId { index: 0, generation: 1 };
        let shape = Shape::Box { half_extents: Vec2::new(5.0, 5.0) };
        let entities = snapshot(&[(b, Vec2::new(100.0, 100.0), shape)]);
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        let reach = (5.0f32 * 5.0f32).sqrt(); // 5*sqrt(2)
        assert_eq!(pick(&refs, 100.0 + reach + 4.0, 100.0, &none), Some(b));
        assert_eq!(pick(&refs, 100.0 + reach + 10.0, 100.0, &none), None);
    }

    #[test]
    fn pick_of_an_empty_world_is_none() {
        let entities: Vec<EntitySnapshot> = vec![];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 50.0, 50.0, &none), None);
    }

    #[test]
    fn pick_skips_marker_bodies() {
        // A marker is drawn as nothing, so it is not pickable: a click on
        // the marker's position falls through to the body behind it, or to
        // nothing if the marker was all there was. The click below lands
        // deepest inside the MARKER (its center), which is exactly the case
        // a handle-less exclusion has to get right — a doomed anchor appears
        // this way, with no handle any site knows yet.
        let marker = EntityId { index: 0, generation: 1 };
        let body = EntityId { index: 1, generation: 1 };
        let entities = [
            EntitySnapshot {
                id: marker,
                shape: Shape::Circle { radius: 10.0 },
                position: Vec2::new(100.0, 100.0),
                velocity: Vec2::ZERO,
                token: 0,
                marker: true,
            },
            EntitySnapshot {
                id: body,
                shape: Shape::Circle { radius: 10.0 },
                position: Vec2::new(105.0, 100.0),
                velocity: Vec2::ZERO,
                token: 0,
                marker: false,
            },
        ];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(pick(&refs, 100.0, 100.0, &none), Some(body), "the marker must fall through");

        // Marker only: there is nothing to pick.
        let only_marker: Vec<&EntitySnapshot> = entities.iter().take(1).collect();
        assert_eq!(pick(&only_marker, 100.0, 100.0, &none), None);
    }
}
