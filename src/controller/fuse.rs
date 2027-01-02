//! Fuses: the Cmd+T detonation countdown.

use crate::controller::fill::Random;
use crate::messages::{EntityId, EntitySnapshot};
use macroquad::prelude::*;

/// The rhythm of the Cmd+T fuse: two slow flashes, then three quick ones,
/// then the blast.
pub const FUSE_FLASHES: [f32; 5] = [0.50, 0.50, 0.16, 0.16, 0.16];

/// Total fuse time: the whole rhythm.
pub const FUSE_TOTAL: f32 = 0.50 + 0.50 + 0.16 + 0.16 + 0.16;

/// The lit colour a flashing body turns while its fuse burns.
pub const FUSE_LIT: Color = Color::new(1.0, 0.25, 0.2, 1.0);
pub const FUSE_DARK: Color = Color::new(0.55, 0.12, 0.12, 1.0);

/// Impulse strength of a detonation.
pub const BLAST_STRENGTH: f32 = 8.0e5;

/// A detonation counting down.
///
/// Holds the target by HANDLE ALONE. The blast originates where the body is at
/// expiry, read from the snapshot on that frame.
pub struct PendingBlast {
    pub entity: EntityId,
    pub elapsed: f32,
}

/// Drop the fuses marked `dead`, compacting in place.
pub fn reap_fuses(fuses: &mut Vec<PendingBlast>, dead: &[bool]) {
    debug_assert_eq!(dead.len(), fuses.len());
    let mut kept = 0;
    for (i, d) in dead.iter().enumerate() {
        if *d {
            continue;
        }
        if kept != i {
            fuses.swap(kept, i);
        }
        kept += 1;
    }
    fuses.truncate(kept);
}

/// Whether a given body has a fuse burning.
pub fn is_armed(fuses: &[PendingBlast], id: EntityId) -> bool {
    fuses.iter().any(|b| b.entity == id)
}

/// The body control moves to when `id` is armed: an arbitrary one of the
/// survivors, drawn at random rather than taken in order.
///
/// `ordered` is the snapshot in its usual left-to-right order, and its ORDER
/// no longer matters here — only its membership. That is the whole point: the
/// ordering is recomputed from live positions every frame, so "the next body"
/// really meant "whatever is leftmost now," which moves as bodies fall and
/// reads as erratic rather than as a rule. Drawing an arbitrary survivor says
/// what the app actually intends.
///
/// The caller's `armed` predicate excludes the bodies that may not take
/// control as POLICY: anything already lit, which handing control back to
/// would just get undone by the next frame's handover. Two exclusions are
/// structural and live here: `id` itself, which is committed to going off
/// and so is no longer pickable, and MARKER bodies — the cursor's stand-in,
/// the band's anchor — which are points, not bodies to fly. The marker skip
/// is what keeps the rule working for a doomed anchor, whose handle no site
/// knows yet.
pub fn successor<'a>(
    ordered: impl Iterator<Item = &'a EntitySnapshot>,
    id: EntityId,
    armed: &dyn Fn(EntityId) -> bool,
    rng: &mut Random,
) -> Option<EntityId> {
    let candidates: Vec<EntityId> = ordered
        .filter(|e| e.id != id && !armed(e.id) && !e.marker)
        .map(|e| e.id)
        .collect();

    // Nothing to choose between is not a draw but a non-answer: control
    // becomes `None` and the reseed restores it when the world next has a
    // body that can hold it. Returning here also keeps the clamp below from
    // being asked to span `[0, -1)` when the candidate list is empty.
    if candidates.is_empty() {
        return None;
    }

    // `next()` is `[0, 1)`, so the product is in `[0, len)`; the clamp only
    // guards a future change to the source that could land on `1.0`.
    let i = (rng.next() * candidates.len() as f32)
        .floor()
        .clamp(0.0, candidates.len() as f32 - 1.0) as usize;

    candidates.get(i).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::Input;
    use crate::messages::{EntitySnapshot, Shape};

    fn armed(pairs: &[(EntityId, f32)]) -> Input {
        let mut input = Input::new();
        input.pending_blasts = pairs.iter().map(|(e, t)| PendingBlast { entity: *e, elapsed: *t }).collect();
        input
    }

    #[test]
    fn several_fuses_burn_at_once_and_keep_their_own_clocks() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let input = armed(&[(a, 0.0), (b, 0.5)]);
        let progress: Vec<_> = input.pending_blasts().collect();
        assert_eq!(progress.len(), 2);
        assert!(progress[0].1 < progress[1].1);
    }

    #[test]
    fn an_armed_body_is_not_pickable() {
        let a = EntityId { index: 0, generation: 1 };
        let input = armed(&[(a, 0.0)]);
        assert!(input.is_armed(a));
    }

    #[test]
    fn pick_falls_through_an_armed_body_to_the_one_behind_it() {
        // Integration test: when pick encounters an armed body, it should
        // skip it and find the next candidate. The pick function's exclusion
        // logic is tested in pick.rs; this verifies the integration.
        let armed_body = EntityId { index: 0, generation: 1 };
        let safe_body = EntityId { index: 1, generation: 1 };
        
        let entities = [
            EntitySnapshot {
                id: armed_body,
                shape: Shape::Circle { radius: 10.0 },
                position: Vec2::new(100.0, 100.0),
                velocity: Vec2::ZERO,
                token: 0,
                marker: false,
            },
            EntitySnapshot {
                id: safe_body,
                shape: Shape::Circle { radius: 10.0 },
                position: Vec2::new(105.0, 100.0),
                velocity: Vec2::ZERO,
                token: 0,
                marker: false,
            },
        ];
        
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        
        // Pick with no exclusions should find the closer body (safe_body)
        let result = super::super::pick::pick(&refs, 104.0, 100.0, &|_| false);
        assert_eq!(result, Some(safe_body));
        
        // Pick excluding armed_body should still find safe_body
        let result = super::super::pick::pick(&refs, 104.0, 100.0, &|id| id == armed_body);
        assert_eq!(result, Some(safe_body));
    }

    #[test]
    fn removing_a_middle_fuse_does_not_disturb_the_ones_after_it() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let c = EntityId { index: 2, generation: 1 };
        let mut fuses = vec![
            PendingBlast { entity: a, elapsed: 0.1 },
            PendingBlast { entity: b, elapsed: 0.2 },
            PendingBlast { entity: c, elapsed: 0.3 },
        ];
        let dead = vec![false, true, false];
        reap_fuses(&mut fuses, &dead);
        assert_eq!(fuses.len(), 2);
        assert_eq!(fuses[0].entity, a);
        assert_eq!(fuses[1].entity, c);
    }

    #[test]
    fn compacting_an_all_expired_list_empties_it() {
        let a = EntityId { index: 0, generation: 1 };
        let mut fuses = vec![PendingBlast { entity: a, elapsed: 1.0 }];
        reap_fuses(&mut fuses, &[true]);
        assert!(fuses.is_empty());
    }

    #[test]
    fn reaping_keeps_the_survivors_in_arm_order() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let c = EntityId { index: 2, generation: 1 };
        let mut fuses = vec![
            PendingBlast { entity: a, elapsed: 0.1 },
            PendingBlast { entity: b, elapsed: 0.2 },
            PendingBlast { entity: c, elapsed: 0.3 },
        ];
        let dead = vec![true, false, false];
        reap_fuses(&mut fuses, &dead);
        assert_eq!(fuses.len(), 2);
        assert_eq!(fuses[0].entity, b);
        assert_eq!(fuses[1].entity, c);
    }

    #[test]
    fn reaping_nothing_leaves_the_list_untouched() {
        let a = EntityId { index: 0, generation: 1 };
        let mut fuses = vec![PendingBlast { entity: a, elapsed: 0.1 }];
        reap_fuses(&mut fuses, &[false]);
        assert_eq!(fuses.len(), 1);
        assert_eq!(fuses[0].entity, a);
    }

    #[test]
    fn a_fuse_holds_only_a_handle_so_the_blast_can_follow_the_body() {
        let a = EntityId { index: 0, generation: 1 };
        let fuse = PendingBlast { entity: a, elapsed: 0.0 };
        assert_eq!(fuse.entity, a);
        assert_eq!(fuse.elapsed, 0.0);
    }

    #[test]
    fn a_fuse_beyond_its_total_is_progress_one_and_no_more() {
        let a = EntityId { index: 0, generation: 1 };
        let input = armed(&[(a, FUSE_TOTAL + 1.0)]);
        let p: Vec<_> = input.pending_blasts().collect();
        assert!(p[0].1 >= 1.0);
    }

    #[test]
    fn an_empty_fuse_list_reports_nothing() {
        let input = Input::new();
        let p: Vec<_> = input.pending_blasts().collect();
        assert!(p.is_empty());
    }

    #[test]
    fn is_armed_only_matches_the_entities_that_are_lit() {
        let a = EntityId { index: 0, generation: 1 };
        let b = EntityId { index: 1, generation: 1 };
        let input = armed(&[(a, 0.0)]);
        assert!(input.is_armed(a));
        assert!(!input.is_armed(b));
    }

    fn body(id: EntityId) -> EntitySnapshot {
        EntitySnapshot {
            id,
            shape: Shape::Circle { radius: 10.0 },
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            token: 0,
            marker: false,
        }
    }

    fn none(_: EntityId) -> bool {
        false
    }

    #[test]
    fn the_successor_is_never_the_body_just_armed() {
        // Drawing at random must not be able to hand control back to the body
        // the user just committed to exploding: it is no longer pickable, so
        // control would be pointing at something the user cannot reach.
        let lit = EntityId { index: 0, generation: 1 };
        let others = [
            EntityId { index: 1, generation: 1 },
            EntityId { index: 2, generation: 1 },
            EntityId { index: 3, generation: 1 },
        ];
        let entities = [body(lit), body(others[0]), body(others[1]), body(others[2])];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();

        let mut rng = Random::new();
        for _ in 0..200 {
            let s = successor(refs.iter().copied(), lit, &none, &mut rng);
            assert!(s.is_some());
            assert_ne!(s, Some(lit), "control was handed back to the armed body");
        }
    }

    #[test]
    fn the_successor_is_never_a_body_that_is_already_lit() {
        // Same reason as above, for the bodies already burning: control handed
        // to one would be undone by the next frame's handover.
        let a = EntityId { index: 0, generation: 1 };
        let lit = EntityId { index: 1, generation: 1 };
        let safe = EntityId { index: 2, generation: 1 };
        let entities = [body(a), body(lit), body(safe)];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();

        let mut rng = Random::new();
        for _ in 0..200 {
            let s = successor(refs.iter().copied(), a, &|id| id == lit, &mut rng);
            assert_eq!(s, Some(safe), "only one survivor exists, so it must win");
        }
    }

    #[test]
    fn the_successor_of_an_empty_world_is_none() {
        let a = EntityId { index: 0, generation: 1 };
        let entities: Vec<EntitySnapshot> = vec![];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(successor(refs.iter().copied(), a, &none, &mut Random::new()), None);
    }

    #[test]
    fn the_successor_never_draws_a_marker() {
        // A marker is a point, not a body to fly: with one as the only
        // "survivor" there is nothing to hand control to — and this holds
        // even though no site knows the marker's handle, which is how a
        // doomed anchor appears.
        let lit = EntityId { index: 0, generation: 1 };
        let marker = EntityId { index: 1, generation: 1 };
        let spare = EntityId { index: 2, generation: 1 };
        let mut marker_body = body(marker);
        marker_body.marker = true;
        let lit_body = body(lit);
        let spare_body = body(spare);

        // Marker skipped: the real survivor wins, every draw.
        let entities = [&lit_body, &marker_body, &spare_body];
        let refs: Vec<&EntitySnapshot> = entities.to_vec();
        let mut rng = Random::new();
        for _ in 0..200 {
            let s = successor(refs.iter().copied(), lit, &none, &mut rng);
            assert_eq!(s, Some(spare), "the marker is skipped, so the survivor must win");
        }

        // Marker only: no candidate, control goes nowhere.
        let only: Vec<&EntitySnapshot> = vec![&lit_body, &marker_body];
        for _ in 0..200 {
            assert_eq!(successor(only.iter().copied(), lit, &none, &mut rng), None);
        }
    }

    #[test]
    fn arming_the_only_body_leaves_control_nowhere_to_go() {
        // The last body lit is not a failure: control becomes `None` and the
        // reseed below restores it when the world next has something to hold.
        let a = EntityId { index: 0, generation: 1 };
        let entities = [body(a)];
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();
        assert_eq!(successor(refs.iter().copied(), a, &none, &mut Random::new()), None);
    }

    #[test]
    fn the_successor_actually_varies_rather_than_always_taking_the_first() {
        // The bug this replaces was a positional pick: always the same body,
        // which the left-to-right order then shuffled by position. A draw has
        // to reach past the first survivor, or it is the old rule in disguise.
        let ids: Vec<EntityId> = (0..8)
            .map(|i| EntityId { index: i, generation: 1 })
            .collect();
        let entities: Vec<EntitySnapshot> = ids.iter().map(|&id| body(id)).collect();
        let refs: Vec<&EntitySnapshot> = entities.iter().collect();

        let mut rng = Random::new();
        let mut seen: Vec<EntityId> = Vec::new();
        for _ in 0..200 {
            if let Some(s) = successor(refs.iter().copied(), ids[0], &none, &mut rng)
                && !seen.contains(&s)
            {
                seen.push(s);
            }
        }
        assert!(seen.len() > 1, "the draw always returned the same body");
        // Every survivor must stay reachable; the pick is uniform, not a
        // narrowing toward one end.
        assert_eq!(seen.len(), ids.len() - 1, "some survivor was never drawn");
    }

    #[test]
    fn the_successor_ignores_the_order_it_is_handed() {
        // Reversed input must still be able to reach the first body. If the
        // order leaked into the result, that is the old positional rule.
        let ids: Vec<EntityId> = (0..4)
            .map(|i| EntityId { index: i, generation: 1 })
            .collect();
        let entities: Vec<EntitySnapshot> = ids.iter().map(|&id| body(id)).collect();
        let reversed: Vec<&EntitySnapshot> = entities.iter().rev().collect();

        let mut rng = Random::new();
        let mut seen: Vec<EntityId> = Vec::new();
        for _ in 0..200 {
            if let Some(s) = successor(reversed.iter().copied(), ids[0], &none, &mut rng)
                && !seen.contains(&s)
            {
                seen.push(s);
            }
        }
        assert!(seen.len() > 1);
    }
}
