use puruspe::utils::factorial;

fn hyper_geometric_series(m: u32, b: u32, c: u32) -> impl Iterator<Item = f64> {
    let m = m as usize;
    let b = b as usize;
    let c = c as usize;

    (0..=m).map(move |n| {
        (-1f64).powi(n as i32) * factorial(m) / factorial(n) / factorial(m - n) * factorial(b + n - 1)
            / factorial(b - 1)
            / (factorial(c + n - 1) / factorial(c - 1))
    })
}

pub trait ReproducingKernel {
    fn value(&self, x1: f64, x2: f64) -> f64;
}

pub struct ReciprocalPowerKernel {
    pub m: u32,
    pub n: u32,

    series_factors: Vec<f64>,
}

impl ReciprocalPowerKernel {
    pub fn new(m: u32, n: u32) -> Self {
        assert!(n > 0, "n factor should be positive");

        // B(m + 1, n) = m! (n - 1)! / (m + n)!, exact for integer arguments
        let beta = factorial(m as usize) * factorial(n as usize - 1) / factorial((m + n) as usize);
        let prefactor = n.pow(2) as f64 * beta;

        let series_factors = hyper_geometric_series(n - 1, m + 1, n + m + 1)
            .map(|b| prefactor * b)
            .collect();

        Self { m, n, series_factors }
    }
}

impl ReproducingKernel for ReciprocalPowerKernel {
    fn value(&self, x1: f64, x2: f64) -> f64 {
        let x_lower = x1.min(x2);
        let x_upper = x1.max(x2);
        let x_ratio = x_lower / x_upper;

        x_upper.powi(-(self.m as i32) - 1)
            * self
                .series_factors
                .iter()
                .enumerate()
                .map(|(k, &b)| b * x_ratio.powi(k as i32))
                .sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_approx_eq;

    /// Closed forms of the reciprocal power kernels (Ho & Rabitz, J. Chem. Phys. 104, 2584 (1996)).
    #[test]
    fn test_reciprocal_power_kernel() {
        /// `(n, m, closed form of the kernel at (x_lower, x_upper))`
        type Case = (u32, u32, fn(f64, f64) -> f64);

        let cases: [Case; 4] = [
            (1, 0, |_, x_upper| 1. / x_upper),
            (1, 4, |_, x_upper| 1. / (5. * x_upper.powi(5))),
            (2, 0, |x_lower, x_upper| 2. / x_upper - 2. / 3. * x_lower / x_upper.powi(2)),
            (2, 6, |x_lower, x_upper| {
                x_upper.powi(-7) / 14. - x_lower * x_upper.powi(-8) / 18.
            }),
        ];

        for (n, m, expected) in cases {
            let kernel = ReciprocalPowerKernel::new(m, n);

            for (x1, x2) in [(1., 1.), (0.5, 2.), (3., 7.5)] {
                let value = kernel.value(x1, x2);

                assert_approx_eq!(value, expected(x1, x2), 1e-14, "n = {n}, m = {m}");
                assert_eq!(value, kernel.value(x2, x1));
            }
        }
    }

    #[test]
    #[should_panic(expected = "n factor should be positive")]
    fn test_reciprocal_power_kernel_zero_n() {
        ReciprocalPowerKernel::new(6, 0);
    }
}
