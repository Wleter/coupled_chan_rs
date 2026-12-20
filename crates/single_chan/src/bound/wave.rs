/// A radial wave function sampled on a grid: `values[i]` at `distances[i]`, with `T` the value in
/// one channel (`f64`) or in all of them.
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

    /// Returns the trapezoid-rule integral of `density(value)` over the radii.
    pub fn integral(&self, density: impl Fn(&T) -> f64) -> f64 {
        let densities: Vec<f64> = self.values.iter().map(density).collect();

        self.distances
            .windows(2)
            .zip(densities.windows(2))
            .map(|(r, d)| 0.5 * (r[1] - r[0]) * (d[0] + d[1]))
            .sum()
    }
}

impl WaveFunction<f64> {
    /// Returns the wave function scaled to unit trapezoid-rule norm `∫ psi^2 dr = 1`.
    pub fn normalized(mut self) -> Self {
        let norm = self.integral(|v| v * v).sqrt();
        for v in &mut self.values {
            *v /= norm;
        }

        self
    }
}

impl WaveFunction<Vec<f64>> {
    /// Returns the wave function scaled to unit trapezoid-rule norm `∫ |Psi|^2 dr = 1`, summed over
    /// the channels.
    pub fn normalized(mut self) -> Self {
        let norm = self.integral(|v| v.iter().map(|x| x * x).sum()).sqrt();
        for v in self.values.iter_mut().flatten() {
            *v /= norm;
        }

        self
    }

    /// Returns the trapezoid-rule weight `∫ psi_i^2 dr` of each channel `i`, which sum to the norm.
    ///
    /// # Panics
    ///
    /// Panics if a value has fewer channels than the first.
    pub fn occupations(&self) -> Vec<f64> {
        let channels = self.values.first().map_or(0, Vec::len);

        (0..channels).map(|i| self.integral(|v| v[i] * v[i])).collect()
    }
}

#[cfg(test)]
mod tests {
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

    /// The trapezoid rule is exact for a piecewise linear density: `psi^2 = r` on a nonuniform grid
    /// from 0 to 2 gives 2.
    #[test]
    fn test_integral_normalized() {
        let distances = vec![0., 0.5, 1.25, 2.];
        let values: Vec<f64> = distances.iter().map(|r: &f64| r.sqrt()).collect();
        let wave = WaveFunction { distances, values };

        assert_approx_eq!(wave.integral(|v| v * v), 2., 1e-15);

        let normalized = wave.clone().normalized();
        assert_approx_eq!(normalized.integral(|v| v * v), 1., 1e-15);
        assert_approx_eq!(normalized.values[3], wave.values[3] / 2f64.sqrt(), 1e-15);
    }

    /// Two channels with the piecewise linear densities `psi_1^2 = r` and `psi_2^2 = 2 - r` on
    /// `0 < r < 2`: occupations 2 and 2, norm 4.
    #[test]
    fn test_occupations_normalized() {
        let distances = vec![0., 0.5, 1.25, 2.];
        let values: Vec<Vec<f64>> = distances.iter().map(|r: &f64| vec![r.sqrt(), (2. - r).sqrt()]).collect();
        let wave = WaveFunction { distances, values };

        let occupations = wave.occupations();
        assert_approx_eq!(occupations[0], 2., 1e-15);
        assert_approx_eq!(occupations[1], 2., 1e-15);

        let normalized = wave.normalized();
        let occupations = normalized.occupations();
        assert_approx_eq!(occupations[0], 0.5, 1e-15);
        assert_approx_eq!(occupations[1], 0.5, 1e-15);
    }
}
