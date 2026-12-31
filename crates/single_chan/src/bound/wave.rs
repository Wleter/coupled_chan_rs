use spline_interpolation::{
    splev,
    splrep,
};

/// A radial wave function sampled on a grid: `values[i]` at `distances[i]`, with `T` the value in
/// one channel (`f64`) or in all of them.
///
/// # Integrals
///
/// The norm and the occupations are integrals, from the first to the last radius, of the spline of
/// degree 5 that interpolates the values, or of the polynomial through all of them if there are
/// fewer than 6. The spline is integrated exactly; its error falls with the sixth power of the
/// spacing of the radii, which does not have to be uniform but has to resolve the oscillations of
/// the wave function.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveFunction<T> {
    /// The radii, increasing.
    pub distances: Vec<f64>,
    /// The values at `distances`.
    pub values: Vec<T>,
}

impl<T> WaveFunction<T> {
    /// The degree of the interpolating splines, see [Integrals](WaveFunction#integrals).
    pub const SPLINE_DEGREE: usize = 5;

    /// Joins the halves of a bound-state wave function propagated outwards and inwards to the
    /// matching radius.
    ///
    /// Each half is given as `(radii, values)` ordered from the matching radius away from it, as
    /// [`WaveStorage::reconstruct`](crate::cc_propagator::WaveStorage::reconstruct) returns them
    /// with `last_first`, and both
    /// start with the same value there, which is kept once.
    ///
    /// # Panics
    ///
    /// Panics if a half has different numbers of radii and values, or if the halves start at
    /// different radii.
    pub fn join_at_match(outward: (Vec<f64>, Vec<T>), inward: (Vec<f64>, Vec<T>)) -> Self {
        let (mut distances, mut values) = outward;
        let (inward_distances, inward_values) = inward;
        assert_eq!(
            distances.len(),
            values.len(),
            "outward half: radii and values differ in number"
        );
        assert_eq!(
            inward_distances.len(),
            inward_values.len(),
            "inward half: radii and values differ in number"
        );
        assert_eq!(
            distances.first(),
            inward_distances.first(),
            "the halves start at different radii"
        );

        distances.reverse();
        values.reverse();
        distances.extend(inward_distances.into_iter().skip(1));
        values.extend(inward_values.into_iter().skip(1));

        Self { distances, values }
    }

    /// Returns the wave function at the radii given by [`spline_points`] for the values `channels`,
    /// or at all of them for `tolerance` 0.
    fn with_spline_points(self, channels: &[Vec<f64>], tolerance: f64) -> Self {
        assert!(tolerance >= 0., "the tolerance {tolerance} is not positive or 0");
        if tolerance == 0. {
            return self;
        }

        let mut kept = vec![false; self.distances.len()];
        for i in spline_points(&self.distances, channels, tolerance) {
            kept[i] = true
        }

        let (distances, values) = (self.distances.into_iter().zip(self.values))
            .zip(kept)
            .filter_map(|(point, kept)| kept.then_some(point))
            .unzip();
        Self { distances, values }
    }
}

impl WaveFunction<f64> {
    /// Returns the integral `∫ psi^2 dr`, see [Integrals](WaveFunction#integrals).
    pub fn squared_norm(&self) -> f64 {
        spline_square_integral(&self.distances, &self.values)
    }

    /// Returns the wave function scaled to `∫ psi^2 dr = 1`, see [`Self::squared_norm`].
    pub fn normalized(mut self) -> Self {
        let norm = self.squared_norm().sqrt();
        for v in &mut self.values {
            *v /= norm;
        }

        self
    }

    /// Returns the wave function at a part of its radii, chosen so that the spline through the
    /// remaining values (see [Integrals](WaveFunction#integrals)) reproduces the others to within
    /// `tolerance` times the largest absolute value.
    ///
    /// The first and the last radius are kept, and all of them for `tolerance` 0. The values are
    /// not changed, so the norm differs slightly.
    ///
    /// # Panics
    ///
    /// Panics if `tolerance` is negative or NaN.
    pub fn reduced(self, tolerance: f64) -> Self {
        let channels = [self.values.clone()];
        self.with_spline_points(&channels, tolerance)
    }
}

impl WaveFunction<Vec<f64>> {
    /// Returns the wave function scaled to `∫ |Psi|^2 dr = 1`, the sum of the
    /// [`occupations`](Self::occupations).
    ///
    /// # Panics
    ///
    /// Panics if a value has fewer channels than the first.
    pub fn normalized(mut self) -> Self {
        let norm = self.occupations().iter().sum::<f64>().sqrt();
        for v in self.values.iter_mut().flatten() {
            *v /= norm;
        }

        self
    }

    /// Returns the integral `∫ psi_i^2 dr` of each channel `i`, which sum to the squared norm, see
    /// [Integrals](WaveFunction#integrals).
    ///
    /// # Panics
    ///
    /// Panics if a value has fewer channels than the first.
    pub fn occupations(&self) -> Vec<f64> {
        (self.channels().iter())
            .map(|values| spline_square_integral(&self.distances, values))
            .collect()
    }

    /// Returns the wave function at a part of its radii, chosen so that the spline through the
    /// remaining values (see [Integrals](WaveFunction#integrals)) reproduces the others to within
    /// `tolerance` times the largest absolute value in any channel.
    ///
    /// The first and the last radius are kept, and all of them for `tolerance` 0. The values are
    /// not changed, so the norm differs slightly.
    ///
    /// # Panics
    ///
    /// Panics if `tolerance` is negative or NaN, or if a value has fewer channels than the first.
    pub fn reduced(self, tolerance: f64) -> Self {
        let channels = self.channels();
        self.with_spline_points(&channels, tolerance)
    }

    /// Returns the values of each channel at all radii.
    fn channels(&self) -> Vec<Vec<f64>> {
        let channels = self.values.first().map_or(0, Vec::len);

        (0..channels).map(|i| self.values.iter().map(|v| v[i]).collect()).collect()
    }
}

/// The positive abscissas and the weights of the 6-point Gauss–Legendre rule on `[-1, 1]`
/// (Abramowitz & Stegun, table 25.4), exact for polynomials up to degree 11.
const GAUSS_LEGENDRE: [(f64, f64); 3] = [
    (0.238619186083197, 0.467913934572691),
    (0.661209386466265, 0.360761573048139),
    (0.932469514203152, 0.171324492379170),
];

/// The spline interpolating values of one channel.
struct Spline {
    knots: Vec<f64>,
    coefficients: Vec<f64>,
    degree: usize,
}

impl Spline {
    /// Returns the spline of degree [`WaveFunction::SPLINE_DEGREE`] interpolating `values` at the
    /// increasing radii `r`, or of the highest degree that fewer points determine.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer than two radii, or if `r` and `values` differ in number.
    fn interpolating(r: &[f64], values: &[f64]) -> Self {
        let degree = WaveFunction::<f64>::SPLINE_DEGREE.min(r.len() - 1);
        let (knots, coefficients, degree) =
            splrep(r, values, None, None, None, Some(degree), None, None, None, None, None, None);

        Self {
            knots,
            coefficients,
            degree,
        }
    }

    fn values(&self, r: &[f64]) -> Vec<f64> {
        splev(&self.knots, &self.coefficients, self.degree, r, 0)
    }

    /// Returns the integral of the square of the spline over the interpolated radii.
    fn square_integral(&self) -> f64 {
        // between the knots the square is a polynomial of at most degree 10, so the rule is exact
        let (points, weights): (Vec<f64>, Vec<f64>) = self.knots[self.degree..self.knots.len() - self.degree]
            .windows(2)
            .flat_map(|k| {
                let middle = 0.5 * (k[0] + k[1]);
                let half = 0.5 * (k[1] - k[0]);

                GAUSS_LEGENDRE
                    .into_iter()
                    .flat_map(move |(x, w)| [(middle - half * x, half * w), (middle + half * x, half * w)])
            })
            .unzip();

        self.values(&points).iter().zip(&weights).map(|(v, w)| w * v * v).sum()
    }
}

/// Returns the integral over the increasing radii `r` of the square of the spline interpolating
/// `values`.
fn spline_square_integral(r: &[f64], values: &[f64]) -> f64 {
    // fewer than two points span no interval
    if r.len() < 2 {
        return 0.;
    }

    Spline::interpolating(r, values).square_integral()
}

/// Returns the increasing indices of the radii `r` whose splines reproduce the values of all
/// `channels` at the other radii to within `tolerance` times the largest absolute value.
///
/// Starts from a few radii and halves (by the number of radii) the intervals between them in which
/// a value is not reproduced, until there are none.
fn spline_points(r: &[f64], channels: &[Vec<f64>], tolerance: f64) -> Vec<usize> {
    const INITIAL_INTERVALS: usize = 10;

    let last = r.len().saturating_sub(1);
    let intervals = INITIAL_INTERVALS.min(last);
    if intervals == 0 {
        return (0..r.len()).collect();
    }

    let largest = channels.iter().flatten().fold(0., |max: f64, v| max.max(v.abs()));
    let mut kept: Vec<usize> = (0..=intervals).map(|i| i * last / intervals).collect();
    loop {
        let kept_r: Vec<f64> = kept.iter().map(|&i| r[i]).collect();
        let mut reproduced = vec![true; kept.len() - 1];
        for values in channels {
            let kept_values: Vec<f64> = kept.iter().map(|&i| values[i]).collect();
            let spline = Spline::interpolating(&kept_r, &kept_values).values(r);

            for (reproduced, ends) in reproduced.iter_mut().zip(kept.windows(2)) {
                *reproduced &= (ends[0] + 1..ends[1]).all(|i| (spline[i] - values[i]).abs() <= tolerance * largest);
            }
        }

        let middles: Vec<usize> = kept
            .windows(2)
            .zip(&reproduced)
            .filter(|(_, reproduced)| !**reproduced)
            .map(|(ends, _)| ends[0].midpoint(ends[1]))
            .collect();
        if middles.is_empty() {
            return kept;
        }

        kept.extend(middles);
        kept.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cc_math_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_join_at_match() {
        let outward = (vec![2., 1.5, 1.], vec![1., 0.5, 0.25]);
        let inward = (vec![2., 3., 4.], vec![1., 0.4, 0.1]);
        let wave = WaveFunction::join_at_match(outward, inward);

        assert_eq!(wave.distances, [1., 1.5, 2., 3., 4.]);
        assert_eq!(wave.values, [0.25, 0.5, 1., 0.4, 0.1]);
    }

    #[test]
    #[should_panic(expected = "the halves start at different radii")]
    fn test_join_at_match_different_radii() {
        WaveFunction::join_at_match((vec![2., 1.], vec![1., 0.5]), (vec![2.5, 3.], vec![1., 0.5]));
    }

    /// A spline of degree 5 reproduces `r^5 - 1` and `r^2` on a nonuniform grid, so their squares
    /// integrate from 0 to 2 to the closed forms `2^11 / 11 - 2^6 / 3 + 2` and `2^5 / 5`.
    #[test]
    fn test_integrals_polynomials() {
        let distances = vec![0., 0.1, 0.3, 0.35, 0.8, 1.1, 1.2, 1.7, 2.];
        let expected = [2048. / 11. - 64. / 3. + 2., 32. / 5.];

        let single = WaveFunction {
            distances: distances.clone(),
            values: distances.iter().map(|r| r.powi(5) - 1.).collect(),
        };
        assert_approx_eq!(single.squared_norm(), expected[0], 1e-13);

        let normalized = single.clone().normalized();
        assert_approx_eq!(normalized.squared_norm(), 1., 1e-13);
        assert_approx_eq!(normalized.values[8], single.values[8] / expected[0].sqrt(), 1e-13);

        let multi = WaveFunction {
            values: distances.iter().map(|r| vec![r.powi(5) - 1., r * r]).collect(),
            distances,
        };
        assert_approx_eq!(iter => multi.occupations(), expected, 1e-13);

        let norm = expected[0] + expected[1];
        let occupations = multi.normalized().occupations();
        assert_approx_eq!(iter => occupations, expected.map(|x| x / norm), 1e-13);
    }

    /// `n <= 6` points determine the polynomial `r^(n - 1)`, whose square integrates from 0 to 1 to
    /// `1 / (2n - 1)`. A single point spans no interval.
    #[test]
    fn test_squared_norm_few_points() {
        for n in 2..=6 {
            let distances: Vec<f64> = (0..n).map(|i| (i as f64 / (n - 1) as f64).powi(2)).collect();
            let values = distances.iter().map(|r| r.powi(n - 1)).collect();
            let wave = WaveFunction { distances, values };

            assert_approx_eq!(wave.squared_norm(), 1. / (2 * n - 1) as f64, 1e-13, "n = {n}");
        }

        let point = WaveFunction {
            distances: vec![1.],
            values: vec![2.],
        };
        assert_eq!(point.squared_norm(), 0.);
    }

    /// `sin(10 r)^2` integrates to `pi / 2` from 0 to `pi`, on a grid with spacings growing 20
    /// times. The relative error is `7e-7` with 200 points (12 per wavelength where they are
    /// sparsest) and 200 times smaller with 400; the sixth order of the spline guarantees `2^6 =
    /// 64`.
    ///
    /// Regression: the trapezoid rule gave the norm with an error of `3.6e-5` for 200 points, only
    /// 4 times smaller for 400.
    #[test]
    fn test_squared_norm_convergence() {
        let error = |n: usize| {
            let distances: Vec<f64> = (0..n)
                .map(|i| PI * (20f64.powf(i as f64 / (n - 1) as f64) - 1.) / 19.)
                .collect();
            let values = distances.iter().map(|r| (10. * r).sin()).collect();

            (WaveFunction { distances, values }.squared_norm() / (PI / 2.) - 1.).abs()
        };

        let (coarse, fine) = (error(200), error(400));
        assert!(coarse < 2e-6, "error = {coarse}");
        assert!(coarse / fine > 64., "errors = {coarse}, {fine}");
    }

    /// Two channels with different oscillations, `sin(10 r) e^(-r)` and `0.1 cos(25 r)`, at 4000
    /// radii with spacings growing 20 times.
    fn two_channels() -> WaveFunction<Vec<f64>> {
        let distances: Vec<f64> = (0..4000).map(|i| PI * (20f64.powf(i as f64 / 3999.) - 1.) / 19.).collect();
        let values = distances.iter().map(|&r| two_channels_at(r).to_vec()).collect();

        WaveFunction { distances, values }
    }

    fn two_channels_at(r: f64) -> [f64; 2] {
        [(10. * r).sin() * (-r).exp(), 0.1 * (25. * r).cos()]
    }

    /// The spline through the kept radii follows the analytic functions also between the original
    /// radii, to within the tolerance times the largest value (0.86), for both channels (at most
    /// 0.99 of it, with 10% allowed between the original radii). It keeps 86, 170 and 360 radii.
    #[test]
    fn test_reduced() {
        let wave = two_channels();
        for (tolerance, max_radii) in [(1e-4, 130), (1e-6, 260), (1e-8, 540)] {
            let reduced = wave.clone().reduced(tolerance);

            assert!(reduced.distances.len() < max_radii, "{} radii", reduced.distances.len());
            assert_eq!(reduced.distances.first(), wave.distances.first());
            assert_eq!(reduced.distances.last(), wave.distances.last());
            for (&r, values) in reduced.distances.iter().zip(&reduced.values) {
                assert_eq!(values[..], two_channels_at(r));
            }

            let r: Vec<f64> = (0..=20000).map(|i| PI * i as f64 / 20000.).collect();
            for (channel, values) in reduced.channels().iter().enumerate() {
                let spline = Spline::interpolating(&reduced.distances, values).values(&r);
                let error = (r.iter().zip(&spline))
                    .map(|(&r, v)| (v - two_channels_at(r)[channel]).abs())
                    .fold(0., f64::max);
                assert!(
                    error < 1.1 * 0.86 * tolerance,
                    "tolerance = {tolerance}, channel {channel}, error = {error}"
                );
            }
        }
    }

    /// A polynomial of degree 5 needs only the initial radii, in one channel as well as in many.
    /// With `tolerance` 0 and with too few radii to drop any, all are kept.
    #[test]
    fn test_reduced_kept_radii() {
        let polynomial = |n: usize| {
            let distances: Vec<f64> = (0..n).map(|i| i as f64 / 100.).collect();
            let values = distances.iter().map(|r| r.powi(5) - r).collect();
            WaveFunction { distances, values }
        };

        assert_eq!(polynomial(101).reduced(1e-12).distances.len(), 11);
        assert_eq!(polynomial(101).reduced(0.), polynomial(101));
        for n in [0, 1, 2, 11] {
            assert_eq!(polynomial(n).reduced(1.), polynomial(n));
        }
    }

    #[test]
    #[should_panic(expected = "is not positive or 0")]
    fn test_reduced_negative_tolerance() {
        two_channels().reduced(-1e-6);
    }
}
