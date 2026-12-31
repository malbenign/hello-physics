//! Bands: the tension law, and the band relation itself.
//!
//! A band is a FORCE MODEL, not a constraint: it pulls two bodies toward
//! each other once they are further apart than its rest length, and it has
//! no position or velocity of its own. That is why bands live beside the
//! arena rather than in it — a `Vec<Band>` next to the slots, identified by
//! its endpoint pair, with no handle to mint and nothing to recycle.

use super::BAND_MAX_STRETCH;
use crate::messages::{BandSpec, Endpoint};

/// A band: two attachment points and the material strung between them.
/// Identity is the endpoint PAIR — the entities, not the offsets — which
/// is what lets attach be idempotent and detach a no-op.
pub struct Band {
    pub a: Endpoint,
    pub b: Endpoint,
    pub spec: BandSpec,
}

/// The tension a band carries at a given separation, in force units.
///
/// Zero at and below the rest length — a band pulls, it never pushes —
/// then grows with the stretch: a linear (Hooke) term plus a cubic term
/// that stiffens as the band stretches far. The constants ride on the
/// band's spec, chosen by the APP (they are a tuning artifact, not a
/// physics constant); the engine only knows how to read them.
///
/// The stretch is clamped at `BAND_MAX_STRETCH`, so the cubic term never
/// runs away: past that point the band pulls as hard as it ever will and
/// no harder. See the constant for why the substep cap cannot cover this.
pub fn tension(dist: f32, spec: &BandSpec) -> f32 {
    let stretch = (dist - spec.rest_length).clamp(0.0, BAND_MAX_STRETCH);
    spec.k_linear * stretch + spec.k_cubic * stretch.powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BAND_MAX_STRETCH;
    use crate::messages::BandSpec;

    /// The app's tuned constants — the tuning record lives app-side, next
    /// to the gesture that sends them.
    fn spec() -> BandSpec {
        BandSpec { rest_length: 20.0, k_linear: 5.0, k_cubic: 0.0009 }
    }

    #[test]
    fn a_slack_band_carries_no_tension() {
        // Below rest length there is nothing to pull with: the stretch is
        // clamped at zero, so a band never pushes.
        assert_eq!(tension(10.0, &spec()), 0.0);
        assert_eq!(tension(0.0, &spec()), 0.0);
    }

    #[test]
    fn a_band_at_rest_length_carries_no_tension() {
        // Exactly at rest: zero stretch, zero pull. The tension grows only
        // past the rest length.
        assert_eq!(tension(20.0, &spec()), 0.0);
    }

    #[test]
    fn past_rest_the_pull_is_linear_plus_cubic() {
        // Stretch 300 px: the linear term gives 5 * 300 = 1500, the cubic
        // 0.0009 * 300^3 = 24300. This sum is the tuning record's
        // "~25,800 at 300px" — the number the app was tuned against.
        let t = tension(320.0, &spec());
        assert!((t - 25800.0).abs() < 1.0, "expected ~25800, got {t}");
    }

    #[test]
    fn the_linear_term_alone_is_hooke() {
        // With the cubic term zeroed, tension is pure Hooke's law.
        let hooke = BandSpec { rest_length: 0.0, k_linear: 2.0, k_cubic: 0.0 };
        assert_eq!(tension(50.0, &hooke), 100.0);
    }

    #[test]
    fn the_cubic_term_dominates_at_far_stretch() {
        // At stretch 100 the cubic term (900) already outweighs the linear
        // one (500); at stretch 300 it outweighs it sixteen-fold. The band
        // stiffens as it goes, which is what makes a long pull feel harsh.
        let s = spec();
        assert!(tension(120.0, &s) > 1000.0, "cubic should lead at stretch 100");
        assert!(tension(320.0, &s) > 10.0 * (5.0 * 300.0), "cubic dominates at 300");
    }

    #[test]
    fn tension_grows_with_separation() {
        // Monotonic past rest — the further the pull, the harder it pulls.
        let s = spec();
        assert!(tension(50.0, &s) < tension(150.0, &s));
        assert!(tension(150.0, &s) < tension(400.0, &s));
    }

    #[test]
    fn tension_is_bounded_past_an_absurd_stretch() {
        // The cubic term has no ceiling of its own: at the app's constants
        // a 5000 px stretch asks for ~1.1e8, which is a launch, not a pull.
        // Clamped, the band tops out at the value it carries at the cap and
        // never exceeds it, however far the endpoints separate.
        let s = spec();
        let at_cap = tension(20.0 + BAND_MAX_STRETCH, &s);
        // The cap is still a strong pull — above the ~51,200 the app needs
        // to lift the heaviest body — so nothing a gesture can reach loses
        // any of its strength. It is merely a ceiling.
        assert!(at_cap > 5.0e4, "the cap must still lift the heaviest body, got {at_cap}");
        for dist in [1000.0, 5000.0, 1.0e5, f32::MAX] {
            assert_eq!(
                tension(dist, &s),
                at_cap,
                "tension at {dist} px must equal the capped value"
            );
        }
        // The runaway the clamp exists to stop, measured: unclamped the law
        // would ask for 0.0009 * 4980^3 ~= 1.1e8 at that same 5000 px.
        let unclamped = 0.0009_f32 * (5000.0_f32 - 20.0).powi(3);
        assert!(unclamped > 1.0e8, "sanity: the unclamped law is a launch");
        assert!(
            at_cap < unclamped / 100.0,
            "the cap must bite hard: {at_cap} vs {unclamped}"
        );
    }

    #[test]
    fn the_clamp_does_not_touch_a_real_pull() {
        // Everything a gesture can actually reach is unmodified: the whole
        // tuning record still holds, so the feel is unchanged. The cap only
        // flattens the region past 400 px of stretch.
        let s = spec();
        for dist in [0.0, 10.0, 20.0, 100.0, 320.0, 420.0] {
            let stretch = (dist - s.rest_length).max(0.0);
            let hooke = s.k_linear * stretch + s.k_cubic * stretch.powi(3);
            assert_eq!(tension(dist, &s), hooke, "dist {dist} must be untouched");
        }
    }
}
