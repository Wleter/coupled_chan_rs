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
        let channels = self.values.first().map_or(0, Vec::len);

        (0..channels)
            .map(|i| {
                let values: Vec<f64> = self.values.iter().map(|v| v[i]).collect();
                spline_square_integral(&self.distances, &values)
            })
            .collect()
    }
}

/// The highest degree of the splines through the values of a wave function.
const SPLINE_DEGREE: usize = 5;

/// The positive abscissas and the weights of the 6-point Gauss–Legendre rule on `[-1, 1]`
/// (Abramowitz & Stegun, table 25.4), exact for polynomials up to degree 11.
const GAUSS_LEGENDRE: [(f64, f64); 3] = [
    (0.238619186083197, 0.467913934572691),
    (0.661209386466265, 0.360761573048139),
    (0.932469514203152, 0.171324492379170),
];

/// Returns the integral over the increasing radii `r` of the square of the spline interpolating
/// `values`.
fn spline_square_integral(r: &[f64], values: &[f64]) -> f64 {
    // fewer than two points span no interval
    if r.len() < 2 {
        return 0.;
    }

    let degree = SPLINE_DEGREE.min(r.len() - 1);
    let (knots, coefficients, _) = splrep(r, values, None, None, None, Some(degree), None, None, None, None, None, None);

    // between the knots the square is a polynomial of at most degree 10, so the rule is exact
    let (points, weights): (Vec<f64>, Vec<f64>) = knots[degree..knots.len() - degree]
        .windows(2)
        .flat_map(|k| {
            let middle = 0.5 * (k[0] + k[1]);
            let half = 0.5 * (k[1] - k[0]);

            GAUSS_LEGENDRE
                .into_iter()
                .flat_map(move |(x, w)| [(middle - half * x, half * w), (middle + half * x, half * w)])
        })
        .unzip();

    splev(&knots, &coefficients, degree, &points, 0)
        .iter()
        .zip(&weights)
        .map(|(v, w)| w * v * v)
        .sum()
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
}
