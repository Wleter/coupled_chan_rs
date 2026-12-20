use std::error::Error;
use std::fmt::Display;

use cc_propagator::BoundaryCondition;

/// The radial range of a bound-state calculation and the conditions at its ends.
///
/// The solution is propagated outwards from `r_min` and inwards from `r_max`, both to the matching
/// radius `r_match`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundRegion {
    r_min: f64,
    r_match: f64,
    r_max: f64,
    inner: BoundaryCondition,
    outer: BoundaryCondition,
}

impl BoundRegion {
    /// Creates the region from `r_min` through `r_match` to `r_max`, with
    /// [`BoundaryCondition::VanishingWkb`] at both ends.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRegion`] unless the radii are finite and `r_min < r_match < r_max`.
    pub fn new(r_min: f64, r_match: f64, r_max: f64) -> Result<Self, InvalidRegion> {
        let radii = [r_min, r_match, r_max];
        if !(radii.iter().all(|r| r.is_finite()) && r_min < r_match && r_match < r_max) {
            return Err(InvalidRegion(radii));
        }

        Ok(Self {
            r_min,
            r_match,
            r_max,
            inner: BoundaryCondition::default(),
            outer: BoundaryCondition::default(),
        })
    }

    /// Returns the region with the given conditions at `r_min` (`inner`) and `r_max` (`outer`).
    pub fn with_boundaries(mut self, inner: BoundaryCondition, outer: BoundaryCondition) -> Self {
        self.inner = inner;
        self.outer = outer;
        self
    }

    /// Returns the radius the outward propagation starts from.
    pub fn r_min(&self) -> f64 {
        self.r_min
    }

    /// Returns the radius where the outward and inward solutions are matched.
    pub fn r_match(&self) -> f64 {
        self.r_match
    }

    /// Returns the radius the inward propagation starts from.
    pub fn r_max(&self) -> f64 {
        self.r_max
    }

    /// Returns the condition at `r_min`.
    pub fn inner(&self) -> BoundaryCondition {
        self.inner
    }

    /// Returns the condition at `r_max`.
    pub fn outer(&self) -> BoundaryCondition {
        self.outer
    }
}

/// The error of [`BoundRegion::new`] for radii `[r_min, r_match, r_max]` that are not finite or
/// not increasing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidRegion(pub [f64; 3]);

impl Display for InvalidRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [r_min, r_match, r_max] = self.0;
        write!(
            f,
            "expected finite r_min < r_match < r_max, got r_min = {r_min}, r_match = {r_match}, r_max = {r_max}"
        )
    }
}

impl Error for InvalidRegion {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bound_region_new() {
        let region = BoundRegion::new(1., 5., 30.).unwrap();
        assert_eq!([region.r_min(), region.r_match(), region.r_max()], [1., 5., 30.]);
        assert_eq!(region.inner(), BoundaryCondition::VanishingWkb);
        assert_eq!(region.outer(), BoundaryCondition::VanishingWkb);

        for radii in [
            [5., 1., 30.],
            [1., 30., 5.],
            [1., 1., 30.],
            [f64::NAN, 5., 30.],
            [1., 5., f64::INFINITY],
        ] {
            let [r_min, r_match, r_max] = radii;
            assert!(BoundRegion::new(r_min, r_match, r_max).is_err(), "radii = {radii:?}");
        }
    }
}
