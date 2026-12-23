//! Fill: random body spawning along the top edge (Cmd+F).

use macroquad::prelude::*;

/// What a click drops into the world: Cmd+click a circle of this radius,
/// Cmd+Shift+click a box of this half-extent.
pub const SPAWN_RADIUS: f32 = 5.0;
pub const SPAWN_HALF: f32 = 5.0;

/// Hold-to-grow bounds.
pub const MAX_RADIUS: f32 = 56.57;
pub const GROWTH_RATE: f32 = 2.1;

/// How often Cmd+F drops a body, in bodies per second.
pub const FILL_RATE: f32 = 5.0;

/// The span a fill body's size is drawn from.
pub const FILL_MIN: f32 = SPAWN_RADIUS;
pub const FILL_MAX: f32 = MAX_RADIUS;

/// Margin kept between a fill body and the window edges.
pub const FILL_MARGIN: f32 = 20.0;

/// How far below the top edge a fill body's CENTRE may sit.
pub const FILL_TOP_BAND: f32 = 40.0;

/// A random source with no dependencies.
pub struct Random(std::collections::hash_map::RandomState, u64);

impl Random {
    pub fn new() -> Self {
        Self(std::collections::hash_map::RandomState::new(), 0)
    }

    /// A uniform float in `[0, 1)`.
    pub fn next(&mut self) -> f32 {
        use std::hash::{BuildHasher, Hasher};
        let mut h = self.0.build_hasher();
        h.write_u64(self.1);
        self.1 = self.1.wrapping_add(1);
        (h.finish() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// A uniform float in `[low, high)`.
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
}

/// Where a fill body is dropped.
pub fn fill_spawn_point(rng: &mut Random, reach: f32, w: f32, h: f32) -> Vec2 {
    let margin = FILL_MARGIN + reach;
    let low = margin;
    let high = (low + FILL_TOP_BAND).min(h - margin).max(low);
    Vec2::new(
        rng.range(margin, (w - margin).max(margin)),
        rng.range(low, high),
    )
}

/// Draw a fill body's extent, most likely at [`FILL_MIN`] and decaying to
/// [`FILL_MAX`].
pub fn fill_extent(rng: &mut Random) -> f32 {
    let t = 1.0 - (1.0 - rng.next()).cbrt();
    FILL_MIN + t * (FILL_MAX - FILL_MIN)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_draws_stay_in_unit_range_and_actually_vary() {
        let mut rng = Random::new();
        for _ in 0..1000 {
            let v = rng.next();
            assert!((0.0..1.0).contains(&v), "draw {v} out of range");
        }
        let first = rng.next();
        let second = rng.next();
        assert!((first - second).abs() > 1e-6, "successive draws must differ");
    }

    #[test]
    fn random_range_covers_exactly_the_requested_span() {
        let mut rng = Random::new();
        for _ in 0..1000 {
            let v = rng.range(10.0, 20.0);
            assert!((10.0..20.0).contains(&v));
        }
    }

    #[test]
    fn fill_spawns_along_the_top_edge_and_never_below_the_band() {
        let mut rng = Random::new();
        for _ in 0..500 {
            let p = fill_spawn_point(&mut rng, 5.0, 800.0, 600.0);
            assert!(p.x >= FILL_MARGIN + 5.0);
            assert!(p.x <= 800.0 - FILL_MARGIN - 5.0);
            assert!(p.y >= FILL_MARGIN + 5.0);
            assert!(p.y <= FILL_MARGIN + 5.0 + FILL_TOP_BAND);
        }
    }

    #[test]
    fn a_huge_body_is_still_inset_far_enough_to_land_on_screen() {
        let mut rng = Random::new();
        let big = MAX_RADIUS;
        let p = fill_spawn_point(&mut rng, big, 800.0, 600.0);
        assert!(p.x >= FILL_MARGIN + big);
        assert!(p.y >= FILL_MARGIN + big);
    }

    #[test]
    fn the_top_band_still_spans_some_distance() {
        let mut rng = Random::new();
        let p = fill_spawn_point(&mut rng, 5.0, 800.0, 600.0);
        let low = FILL_MARGIN + 5.0;
        let high = low + FILL_TOP_BAND;
        assert!(p.y >= low);
        assert!(p.y <= high);
        assert!(high > low);
    }

    #[test]
    fn a_short_window_does_not_invert_the_band() {
        let mut rng = Random::new();
        let p = fill_spawn_point(&mut rng, 5.0, 800.0, 100.0);
        assert!(p.y >= FILL_MARGIN + 5.0);
    }

    #[test]
    fn fill_extent_stays_inside_the_band_and_reaches_the_large_end() {
        let mut rng = Random::new();
        for _ in 0..1000 {
            let e = fill_extent(&mut rng);
            assert!((FILL_MIN..=FILL_MAX).contains(&e), "extent {e} out of [{FILL_MIN}, {FILL_MAX}]");
        }
        let mut biggest = FILL_MIN;
        for _ in 0..10000 {
            biggest = biggest.max(fill_extent(&mut rng));
        }
        assert!(biggest > FILL_MAX * 0.9, "large end unreachable: max was {biggest}");
    }

    fn fill_extent_at(p: f32) -> f32 {
        FILL_MIN + p * (FILL_MAX - FILL_MIN)
    }

    #[test]
    fn fill_extent_is_most_likely_small_and_thins_outward() {
        let mut rng = Random::new();
        let mut small = 0;
        let mut large = 0;
        let n = 20000;
        for _ in 0..n {
            let e = fill_extent(&mut rng);
            if e < fill_extent_at(0.25) { small += 1; }
            if e > fill_extent_at(0.75) { large += 1; }
        }
        let frac_small = small as f32 / n as f32;
        let frac_large = large as f32 / n as f32;
        assert!(frac_small > 0.5, "only {frac_small:.2} in the small quartile");
        assert!(frac_large < 0.3, "{frac_large:.2} in the large quartile");
        assert!(frac_small > frac_large * 2.0);
    }

    #[test]
    fn fill_extent_concentrates_mass_toward_the_small_end() {
        let mut rng = Random::new();
        let n = 20000;
        let mut under_20 = 0u32;
        for _ in 0..n {
            if fill_extent(&mut rng) < 20.0 { under_20 += 1; }
        }
        let frac = under_20 as f32 / n as f32;
        assert!(frac > 0.5, "only {frac:.2} landed under extent 20");
    }
}
