use std::ops::{
    Add,
    Mul,
};

use crate::single_channel::{
    WFunction,
    local_wavelength,
};
use crate::step_strategy::ConstRefStepStrat;
use crate::{
    Boundary,
    ConnectionWatcher,
    Direction,
    Propagator,
    Ratio,
    Solution,
    WithConnectionWatcher,
};

/// Returns `W^(m)(r)` for `m = 0..=4` from `w[k] = W(r + (k - 2) h)`, `k = 0..5`, by five-point
/// central differences.
///
/// Their rounding errors `~ ε W / h^m` enter [`taylor_solution`] multiplied by `h^(m + 2)`, so
/// they are harmless also for tiny `h`.
pub(crate) fn w_derivatives<T>(w: [T; 5], h: f64) -> [T; 5]
where
    T: Clone + Add<Output = T>,
    f64: Mul<T, Output = T>,
{
    // `sum_k coefficients[k] w[k] / (denominator h^m)`; written with divisions only, since the
    // bound `f64: Mul<T>` hides `f64: Mul<f64>` here
    let combination = |coefficients: [f64; 5], denominator: f64, m: i32| {
        (0..5)
            .map(|k| (coefficients[k] / denominator / h.powi(m)) * w[k].clone())
            .reduce(|sum, term| sum + term)
            .expect("five terms")
    };

    [
        w[2].clone(),
        combination([1., -8., 0., 8., -1.], 12., 1),
        combination([-1., 16., -30., 16., -1.], 12., 2),
        combination([-1., 2., 0., -2., 1.], 2., 3),
        combination([1., -4., 6., -4., 1.], 1., 4),
    ]
}

/// Returns `psi(r + s)` for each shift `s`, where `psi'' = -W psi`, `psi(r) = value` and
/// `psi'(r) = derivative`, from its Taylor series to order 12.
///
/// The derivatives follow from `psi^(n + 2) = -sum_m C(n, m) W^(m) psi^(n - m)` with
/// `w_derivatives[m] = W^(m)(r)` from [`w_derivatives`]; higher derivatives of `W` are taken as
/// zero, which enters at order 7. `mul(a, b)` is the product `a b` (`W` acts from the left).
pub(crate) fn taylor_solution<T, const N: usize>(
    w_derivatives: &[T; 5],
    value: T,
    derivative: T,
    shifts: [f64; N],
    mul: impl Fn(&T, &T) -> T,
) -> [T; N]
where
    T: Clone + Add<Output = T>,
    f64: Mul<T, Output = T>,
{
    const ORDER: usize = 12;

    let mut derivatives = Vec::with_capacity(ORDER + 1);
    derivatives.push(value);
    derivatives.push(derivative);
    for n in 0..=ORDER - 2 {
        let mut binomial = 1.;
        let mut next = None;
        for m in 0..=n.min(4) {
            let term = -binomial * mul(&w_derivatives[m], &derivatives[n - m]);
            next = Some(match next {
                None => term,
                Some(sum) => sum + term,
            });
            binomial *= (n - m) as f64 / (m + 1) as f64;
        }
        derivatives.push(next.expect("at least one term"));
    }

    // sum_n s^n / n! psi^(n) by Horner's scheme
    shifts.map(|s| {
        (0..ORDER).rev().fold(derivatives[ORDER].clone(), |sum, n| {
            derivatives[n].clone() + (s / (n + 1) as f64) * sum
        })
    })
}

/// doi: 10.1063/1.435384
pub struct RatioNumerov<'a, W: WFunction> {
    w_function: &'a W,
    step: ConstRefStepStrat,

    solution: Solution<Ratio<f64>>,
    wave_storage: Option<&'a mut dyn ConnectionWatcher<f64>>,

    // `f = 1 + dr² W / 12` at `r`, `r - dr` and `r - 2 dr`
    f: f64,
    f_last: f64,
    f_prev_last: f64,
    prev_sol: Ratio<f64>,

    // `W` at `r`, `r - dr` and `r - 2 dr`
    w_function_buffer: f64,
    w_last: f64,
    w_prev_last: f64,
}

/// Returns the Numerov factor `f = 1 + dr² W / 12` of `F = f psi`.
fn numerov_f(dr: f64, w: f64) -> f64 {
    1. + dr * dr / 12. * w
}

impl<'a, W: WFunction> RatioNumerov<'a, W> {
    pub fn new(w_function: &'a W, step: ConstRefStepStrat, boundary: Boundary<f64>) -> Self {
        let r = boundary.r_start;
        let dr = match boundary.direction {
            Direction::Inwards => -(step.init_step(r).abs()),
            Direction::Outwards => step.init_step(r).abs(),
        };

        // W(r + k dr) for k = -2..=2
        let w = [-2., -1., 0., 1., 2.].map(|k| w_function.value(r + k * dr));

        let f_prev_last = numerov_f(dr, w[0]);
        let f_last = numerov_f(dr, w[1]);
        let f = numerov_f(dr, w[2]);

        // The ratios F(r) / F(r - dr) and F(r - dr) / F(r - 2 dr) of `F = f psi` need psi behind
        // the start
        let [psi_last, psi_prev_last] = taylor_solution(
            &w_derivatives(w, dr),
            boundary.value,
            boundary.derivative,
            [-dr, -2. * dr],
            |a, b| a * b,
        );
        let sol = Ratio(f * boundary.value / (f_last * psi_last));
        let prev_sol = Ratio(f_last * psi_last / (f_prev_last * psi_prev_last));

        Self {
            w_function,
            step,
            solution: Solution { r, dr, sol },
            wave_storage: None,
            f,
            f_last,
            f_prev_last,
            prev_sol,

            w_function_buffer: w[2],
            w_last: w[1],
            w_prev_last: w[0],
        }
    }

    // The `f` factors of a new step size are rebuilt from the stored `W`, not rescaled as
    // `f / 4 + 3 / 4` or `4 f - 3`: for a small `dr`, `f` holds `dr² W / 12` only to a rounding
    // error `~ ε` large relative to it, and rescaling by 4 at each doubling would keep that
    // relative error while the term grows.

    fn halve_the_step(&mut self) {
        // psi(r) / psi(r - dr), then the ratio of `F` for the halved step
        self.solution.sol.0 *= self.f_last / self.f;
        self.solution.dr /= 2.;
        let dr = self.solution.dr;
        self.f = numerov_f(dr, self.w_function_buffer);
        self.f_last = numerov_f(dr, self.w_last);
        self.solution.sol.0 *= self.f / self.f_last;

        // F(r - dr) from the Numerov recurrence F(r) + F(r - 2 dr) = U(r - dr) F(r - dr)
        let w_half = self.w_function.value(self.solution.r - dr);
        let f_half = numerov_f(dr, w_half);
        let u = 12.0 / f_half - 10.0;

        let sol_half = (self.solution.sol.0 + 1.) / u;

        self.f_prev_last = self.f_last;
        self.f_last = f_half;
        self.w_prev_last = self.w_last;
        self.w_last = w_half;

        self.prev_sol.0 = sol_half;
        self.solution.sol.0 /= sol_half;
    }

    fn double_the_step(&mut self) {
        // psi(r) / psi(r - 2 dr), then the ratio of `F` for the doubled step
        self.solution.sol.0 *= self.prev_sol.0;
        self.solution.sol.0 *= self.f_prev_last / self.f;

        self.solution.dr *= 2.0;
        let dr = self.solution.dr;

        self.f = numerov_f(dr, self.w_function_buffer);
        self.f_last = numerov_f(dr, self.w_prev_last);
        self.w_last = self.w_prev_last;

        self.solution.sol.0 *= self.f / self.f_last;

        // `prev_sol`, `f_prev_last` and `w_prev_last` would need the point `r - 2 dr` of the
        // doubled step; they are unused until `perform_step` sets them
    }

    fn perform_step(&mut self) {
        self.solution.r += self.solution.dr;

        let w_new = self.w_function.value(self.solution.r);

        let u = 12.0 / self.f - 10.0;
        let sol_new = u - 1. / self.solution.sol.0;

        self.prev_sol = self.solution.sol;
        self.solution.sol.0 = sol_new;

        self.f_prev_last = self.f_last;
        self.f_last = self.f;
        self.f = numerov_f(self.solution.dr, w_new);

        self.w_prev_last = self.w_last;
        self.w_last = self.w_function_buffer;
        self.w_function_buffer = w_new;

        if let Some(w) = &mut self.wave_storage {
            w.connection_at(self.solution.r, &(self.f / self.f_last / self.solution.sol.0));
        }
    }
}

impl<W: WFunction> Propagator<Ratio<f64>> for RatioNumerov<'_, W> {
    fn step(&mut self) -> &Solution<Ratio<f64>> {
        let wavelength = local_wavelength(self.w_function_buffer);
        let dr = self.step.get_step(self.solution.r, self.solution.dr, wavelength).abs();

        if dr >= 2.0 * self.solution.dr.abs() {
            self.double_the_step()
        }

        while dr < self.solution.dr.abs() {
            self.halve_the_step();
        }

        self.perform_step();

        &self.solution
    }

    fn propagate_to(&mut self, r: f64) -> &Solution<Ratio<f64>> {
        while (self.solution.r - r) * self.solution.dr.signum() < 0. {
            self.step();
        }

        &self.solution
    }
}

impl<'a, W: WFunction> WithConnectionWatcher<'a, f64> for RatioNumerov<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<f64>) {
        self.wave_storage = Some(wave_storage)
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::test_utils::AnalyticChannel;

    /// The Taylor start against analytic solutions: exact up to the series truncation for linear
    /// `W`, and up to the neglected `W^(5)` for `1/r^4`.
    #[test]
    fn test_taylor_solution() {
        // (channel, r, stencil step, shifts, tolerance)
        let cases = [
            // the order-12 truncation is ~1e-16 here (9e-11 at |s| = 0.5)
            (AnalyticChannel::linear(1., 0.), -2., 1e-2, [-0.2, -0.1, 0.2], 1e-12),
            (AnalyticChannel::linear(1., 0.), 1.3, 1e-2, [-0.2, -0.1, 0.2], 1e-12),
            (AnalyticChannel::power_law(4, 0.2), 0.5, 1e-3, [-2e-3, -1e-3, 1e-3], 1e-12),
        ];

        for (channel, r, h, shifts, tolerance) in cases {
            let w = [-2., -1., 0., 1., 2.].map(|k| (channel.w)(r + k * h));
            let (value, derivative) = (channel.wave)(r);

            let values = taylor_solution(&w_derivatives(w, h), value, derivative, shifts, |a, b| a * b);
            for (s, value) in shifts.into_iter().zip(values) {
                assert_approx_eq!(value, (channel.wave)(r + s).0, tolerance, "r = {r}, s = {s}");
            }
        }
    }
}
