//! The thrust hold: the band state machine.
//!
//! Turns "hold the left button" into the commands a band needs — spawn the
//! anchor, drag it, attach, detach — plus the doomed-anchor cleanup for a
//! release that lands before the engine has minted the anchor.
//!
//! The state machine reads NO macroquad input of its own: `update` samples
//! the button and the cursor and passes them in, so the whole gesture is
//! testable headlessly against fake snapshots, the way pick and fuse are.
//! The engine never learns a gesture exists — it sees a tiny immovable
//! marker body, an `Update` per frame, and an `AttachBand`.

use crate::messages::{BandSpec, Command, Endpoint, EntityId, EntitySnapshot, Shape};
use macroquad::math::Vec2;
use std::sync::mpsc::Sender;

/// Radius of the tiny immovable MARKER body that stands in for the cursor.
/// The renderer draws nothing for a marker, so the anchor reads as the
/// point the band line ends at rather than a dot, and it collides with
/// nothing — bodies pass through it. The radius only matters as a shape
/// the engine can simulate; pick keeps its distance through the
/// controller's exclusion, not through the drawing.
pub const ANCHOR_RADIUS: f32 = 2.0;

/// The band's material — the app's tuning record, carried over verbatim
/// from the spring math this gesture replaced. The engine owns the law that
/// reads these numbers; the app owns the numbers, because they are trial
/// and error against the heaviest body, not a physics constant.
///
/// Tuned so the band can lift the heaviest body (a ~57px box, mass ~128)
/// from closer range: that needs a force of mass x gravity = ~51,200, and
/// these constants give ~25,800 at 300px. The band reaches that force at
/// ~430px, so very heavy bodies need a tighter pull — a deliberate trade
/// for letting light bodies respond snappily.
pub const BAND: BandSpec = BandSpec { rest_length: 20.0, k_linear: 5.0, k_cubic: 0.0009 };

/// A thrust hold in progress: the anchor spawn we sent (token), the body
/// being pulled, and the anchor's handle once the engine has minted it.
/// The same pending/token dance the grow gesture runs: the handle arrives a
/// tick after the request, keyed by the token we chose.
pub struct BandHold {
    /// The correlation token of the anchor's `Spawn`.
    pub token: u32,
    /// The controlled body the band pulls — its other end.
    pub target: EntityId,
    /// The anchor's handle, once the engine has minted it.
    pub anchor: Option<EntityId>,
}

/// Start a hold: spend a token and spawn the anchor at the cursor. The
/// caller owns the token counter; the band starts its work one frame later,
/// when the engine has published the handle (or never, if the button is
/// released first — see [`BandHold::settle`]).
pub fn start(cmd_tx: &Sender<Command>, cursor: Vec2, target: EntityId, token: u32) -> BandHold {
    let _ = cmd_tx.send(Command::Spawn {
        position: cursor,
        velocity: Vec2::ZERO,
        shape: Shape::Circle { radius: ANCHOR_RADIUS },
        token,
        // The anchor is a MARKER: drawn as nothing, colliding with nothing —
        // a point the band ends at, not a body in the way.
        marker: true,
    });
    BandHold { token, target, anchor: None }
}

impl BandHold {
    /// Advance one held frame. With the anchor in hand, drag it to the
    /// cursor — one `Update`, no force math, the engine's band law does the
    /// pulling. Before the engine has minted it (one tick of latency), skip
    /// until it has: the `Spawn` already happened, so nothing is lost. The
    /// resolving frame pins the anchor in place AND puts it under the cursor
    /// in the same command, then strings the band.
    pub fn advance(&mut self, cmd_tx: &Sender<Command>, cursor: Vec2, entities: &[&EntitySnapshot]) {
        match self.anchor {
            Some(anchor) => {
                let _ = cmd_tx.send(Command::Update {
                    entity: anchor,
                    shape: None,
                    immovable: None,
                    position: Some(cursor),
                });
            }
            None => {
                if let Some(e) = entities.iter().find(|e| e.token == self.token) {
                    let anchor = e.id;
                    let _ = cmd_tx.send(Command::Update {
                        entity: anchor,
                        shape: None,
                        immovable: Some(true),
                        position: Some(cursor),
                    });
                    let _ = cmd_tx.send(Command::AttachBand {
                        a: Endpoint { entity: anchor, offset: Vec2::ZERO },
                        b: Endpoint { entity: self.target, offset: Vec2::ZERO },
                        spec: BAND,
                    });
                    self.anchor = Some(anchor);
                }
            }
        }
    }

    /// Settle the hold: detach the band and retire the anchor. If the
    /// engine never minted it, the spawn is still in flight and nobody knows
    /// the handle to retire — return the token to DOOM instead, and the
    /// frame the engine publishes the anchor it gets despawned, not used.
    pub fn settle(&self, cmd_tx: &Sender<Command>) -> Option<u32> {
        match self.anchor {
            Some(anchor) => {
                let _ = cmd_tx.send(Command::DetachBand { a: anchor, b: self.target });
                let _ = cmd_tx.send(Command::Despawn { entity: anchor });
                None
            }
            None => Some(self.token),
        }
    }
}

/// Retire a doomed anchor the moment the engine publishes it. Returns
/// whether it appeared — the caller keeps the token parked until it does.
/// This is cleanup, not a gesture: it runs even while a modal overlay is up,
/// so the world never carries a doomed anchor, not even for a question.
pub fn resolve_doomed(cmd_tx: &Sender<Command>, token: u32, entities: &[&EntitySnapshot]) -> bool {
    if let Some(e) = entities.iter().find(|e| e.token == token) {
        let _ = cmd_tx.send(Command::Despawn { entity: e.id });
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::EntitySnapshot;

    fn handle(index: u32) -> EntityId {
        EntityId { index, generation: 0 }
    }

    /// A fake entity with the given handle and token, at the origin — the
    /// same fixture pattern the pick and fuse tests run.
    fn entity(id: EntityId, token: u32) -> EntitySnapshot {
        EntitySnapshot {
            id,
            shape: Shape::Circle { radius: 5.0 },
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            token,
            marker: false,
        }
    }

    /// The kind labels of a drained command list, for order assertions.
    fn kinds(cmds: &[Command]) -> Vec<&'static str> {
        cmds.iter()
            .map(|c| match c {
                Command::Spawn { .. } => "spawn",
                Command::Update { .. } => "update",
                Command::AttachBand { .. } => "attach",
                Command::DetachBand { .. } => "detach",
                Command::Despawn { .. } => "despawn",
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn starting_a_hold_spawns_the_anchor_at_the_cursor() {
        let (tx, rx) = std::sync::mpsc::channel();
        let target = handle(0);
        let hold = start(&tx, Vec2::new(120.0, 60.0), target, 7);
        assert_eq!(hold.token, 7);
        assert_eq!(hold.target, target);
        assert_eq!(hold.anchor, None);
        match rx.try_recv() {
            Ok(Command::Spawn { position, velocity, shape, token, marker }) => {
                assert_eq!(position, Vec2::new(120.0, 60.0));
                assert_eq!(velocity, Vec2::ZERO);
                assert_eq!(token, 7);
                assert!(matches!(shape, Shape::Circle { radius } if radius == ANCHOR_RADIUS));
                assert!(marker, "the anchor is a marker: invisible and non-colliding");
            }
            Ok(_) => panic!("a hold must spawn its anchor, nothing else"),
            Err(_) => panic!("starting a hold must spawn the anchor"),
        }
    }

    #[test]
    fn an_unminted_anchor_is_skipped_until_the_engine_publishes_it() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut hold = BandHold { token: 3, target: handle(0), anchor: None };
        // The snapshot does not carry token 3 yet: nothing is sent, and the
        // hold stays parked rather than attaching to the wrong body.
        let stranger = entity(handle(9), 4);
        let entities = vec![&stranger];
        hold.advance(&tx, Vec2::new(10.0, 10.0), &entities);
        assert!(rx.try_recv().is_err(), "an unminted anchor sends nothing");
        assert_eq!(hold.anchor, None);
    }

    #[test]
    fn the_resolving_frame_pins_the_anchor_and_strings_the_band() {
        let (tx, rx) = std::sync::mpsc::channel();
        let anchor = handle(1);
        let target = handle(0);
        let mut hold = BandHold { token: 3, target, anchor: None };
        let minted = entity(anchor, 3);
        let entities = vec![&minted];
        hold.advance(&tx, Vec2::new(50.0, 40.0), &entities);

        assert_eq!(hold.anchor, Some(anchor));
        let cmds: Vec<Command> = rx.try_iter().collect();
        assert_eq!(kinds(&cmds), ["update", "attach"]);
        match &cmds[0] {
            Command::Update { entity, immovable, position, .. } => {
                assert_eq!(*entity, anchor);
                assert_eq!(*immovable, Some(true), "the anchor is pinned, not dropped");
                assert_eq!(*position, Some(Vec2::new(50.0, 40.0)));
            }
            _ => unreachable!(),
        }
        match &cmds[1] {
            Command::AttachBand { a, b, spec } => {
                assert_eq!(a.entity, anchor);
                assert_eq!(a.offset, Vec2::ZERO);
                assert_eq!(b.entity, target);
                assert_eq!(b.offset, Vec2::ZERO);
                assert_eq!(spec.rest_length, BAND.rest_length);
                assert_eq!(spec.k_linear, BAND.k_linear);
                assert_eq!(spec.k_cubic, BAND.k_cubic);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn held_frames_just_drag_the_anchor() {
        // No force math reaches the app: a held frame is one `Update` with
        // only the position set — shape and pin untouched.
        let (tx, rx) = std::sync::mpsc::channel();
        let anchor = handle(1);
        let mut hold = BandHold { token: 3, target: handle(0), anchor: Some(anchor) };
        let minted = entity(anchor, 3);
        let entities = vec![&minted];
        hold.advance(&tx, Vec2::new(1.0, 2.0), &entities);
        hold.advance(&tx, Vec2::new(3.0, 4.0), &entities);

        let cmds: Vec<Command> = rx.try_iter().collect();
        assert_eq!(cmds.len(), 2);
        match &cmds[1] {
            Command::Update { entity, shape, immovable, position } => {
                assert_eq!(*entity, anchor);
                assert!(shape.is_none(), "shape untouched");
                assert_eq!(*immovable, None);
                assert_eq!(*position, Some(Vec2::new(3.0, 4.0)));
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn settling_detaches_and_retires_the_anchor() {
        let (tx, rx) = std::sync::mpsc::channel();
        let hold = BandHold { token: 3, target: handle(0), anchor: Some(handle(1)) };
        let doomed = hold.settle(&tx);
        assert_eq!(doomed, None, "a resolved anchor is retired now, not doomed");
        let cmds: Vec<Command> = rx.try_iter().collect();
        assert_eq!(kinds(&cmds), ["detach", "despawn"]);
    }

    #[test]
    fn settling_before_resolution_dooms_the_token_instead() {
        // The spawn is in flight and nobody knows the handle to retire it:
        // nothing can be sent, and the token must survive the release.
        let (tx, rx) = std::sync::mpsc::channel();
        let hold = BandHold { token: 3, target: handle(0), anchor: None };
        let doomed = hold.settle(&tx);
        assert_eq!(doomed, Some(3));
        assert!(rx.try_iter().next().is_none(), "nothing can be sent without a handle");
    }

    #[test]
    fn a_doomed_anchor_is_despawned_the_frame_it_appears() {
        let (tx, rx) = std::sync::mpsc::channel();
        let ghost = handle(5);
        let minted = entity(ghost, 3);
        let entities = vec![&minted];
        assert!(resolve_doomed(&tx, 3, &entities), "the token appeared: retire it");
        match rx.try_recv() {
            Ok(Command::Despawn { entity }) => assert_eq!(entity, ghost),
            Ok(_) => panic!("the doomed anchor must be despawned, not something else"),
            Err(_) => panic!("a doomed anchor must be retired on sight"),
        }

        // A token that has not appeared yet resolves to nothing, and the
        // caller keeps it parked.
        let (tx2, rx2) = std::sync::mpsc::channel();
        let stranger = entity(handle(6), 4);
        let absent = vec![&stranger];
        assert!(!resolve_doomed(&tx2, 3, &absent));
        assert!(rx2.try_iter().next().is_none());
    }
}
