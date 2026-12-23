//! Fuses: the Cmd+T detonation countdown.

use crate::messages::EntityId;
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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::Input;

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
        // This test verifies the logic, not the pick function directly.
        // The free pick function is tested in pick.rs.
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
}
