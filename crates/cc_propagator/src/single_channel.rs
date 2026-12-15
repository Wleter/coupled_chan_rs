use crate::{
    LogDeriv,
    Propagator,
    WaveStorage,
    WithConnectionWatcher,
    WithNodeCount,
};

pub mod airy;
pub mod log_derivative;
pub mod numerov;

pub trait SingleChanLogDerivPropagator<'a>:
    Propagator<LogDeriv<f64>> + WithNodeCount + WithConnectionWatcher<'a, f64>
{
}
impl<'a, T: Propagator<LogDeriv<f64>> + WithNodeCount + WithConnectionWatcher<'a, f64>> SingleChanLogDerivPropagator<'a>
    for T
{
}

/// Trait for representing W function
/// in an equation y''(x) + W(x) y(x) = 0
pub trait WFunction {
    fn value(&self, r: f64) -> f64;
}

#[inline]
fn local_wavelength(w_function: f64) -> f64 {
    2. * std::f64::consts::PI / w_function.abs().sqrt()
}

impl WaveStorage<f64> {
    /// Reconstructs the wavefunction at the stored radii.
    ///
    /// `wave_init` is the wavefunction at the first stored radius, or at the last one if
    /// `last_first` is `true`. Returns the radii and the values, ordered starting from that radius.
    pub fn reconstruct(&self, wave_init: f64, last_first: bool) -> (Vec<f64>, Vec<f64>) {
        if self.rs.is_empty() {
            return (vec![], vec![]);
        }

        let mut values = Vec::with_capacity(self.connections.len());
        let mut wave_recent = wave_init;

        values.push(wave_recent);
        let rs = if last_first {
            for c in self.connections.iter().skip(1).rev() {
                wave_recent *= c;
                values.push(wave_recent)
            }

            self.rs.iter().rev().copied().collect()
        } else {
            for c in self.connections.iter().skip(1) {
                wave_recent /= c;
                values.push(wave_recent)
            }
            self.rs.clone()
        };

        (rs, values)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cc_math_utils::assert_approx_eq;

    use crate::single_channel::airy::AiryLogDerivative;
    use crate::single_channel::log_derivative::LogDerivative;
    use crate::single_channel::numerov::RatioNumerov;
    use crate::step_strategy::{
        ConstRefStepStrat,
        LinearRefStepStrat,
    };
    use crate::test_utils::propagate_recorded;
    use crate::{
        Boundary,
        Direction,
        Solution,
    };

    use super::*;

    struct SingleValue(f64);

    impl WFunction for SingleValue {
        fn value(&self, _r: f64) -> f64 {
            self.0
        }
    }

    // The exact solution for `W = K^2` and the boundary below is `cos(K r)`.
    const K: f64 = 5.;
    const W: SingleValue = SingleValue(K * K);
    /// Propagation ends, chosen away from the nodes of `cos(K r)`.
    const R_ENDS: [f64; 2] = [PI / (3. * K), 2. * PI / (3. * K)];

    fn boundary(direction: Direction) -> Boundary<f64> {
        Boundary {
            r_start: 0.,
            direction,
            value: 1.,
            derivative: 0.,
        }
    }

    /// Reconstructs the wavefunction in both directions and checks the far end against `cos(K r)`.
    fn assert_wave(storage: &WaveStorage<f64>, err: f64) {
        for last_first in [false, true] {
            let r_init = if last_first {
                *storage.rs.last().unwrap()
            } else {
                storage.rs[0]
            };
            let (rs, wave) = storage.reconstruct(f64::cos(K * r_init), last_first);

            assert_approx_eq!(f64::cos(K * rs.last().unwrap()), *wave.last().unwrap(), err);
        }
    }

    fn assert_log_deriv(sol: &Solution<LogDeriv<f64>>, storage: &WaveStorage<f64>) {
        assert_approx_eq!(-K * f64::tan(K * sol.r), sol.sol.0, 1e-4);
        assert_wave(storage, 1e-4);
    }

    #[test]
    pub fn test_single_chan_numerov() {
        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let numerov = RatioNumerov::new(&W, ConstRefStepStrat::Fixed { dr: 1e-4 }, boundary(Direction::Outwards));
            let sol = propagate_recorded(numerov, &mut storage, r);

            assert_approx_eq!(f64::cos(K * sol.r) / f64::cos(K * (sol.r - sol.dr)), sol.sol.0, 1e-4);
            assert_wave(&storage, 1e-3);
        }
    }

    #[test]
    pub fn test_single_chan_numerov_inwards() {
        // the step doubles from `dr_min` until doubling would exceed `wavelength / wave_ratio`
        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-5,
            dr_max: 1e-3,
            wave_ratio: 1000.,
        };
        let mut numerov = RatioNumerov::new(&W, step, boundary(Direction::Inwards));

        let sol = numerov.propagate_to(-R_ENDS[0]);
        assert_approx_eq!(sol.dr, -6.4e-4, 1e-10);
        assert_approx_eq!(f64::cos(K * sol.r) / f64::cos(K * (sol.r - sol.dr)), sol.sol.0, 1e-4);
    }

    #[test]
    pub fn test_single_chan_log_derivative() {
        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator = LogDerivative::new(&W, ConstRefStepStrat::Fixed { dr: 1e-3 }, boundary(Direction::Outwards));
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }

    #[test]
    pub fn test_single_chan_airy_log_derivative() {
        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator =
                AiryLogDerivative::new(&W, LinearRefStepStrat::Fixed { dr: 1e-3 }, boundary(Direction::Outwards));
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }
}

/// Comparisons with analytic solutions of `psi'' = -W psi`, propagated outwards from the exact
/// value and derivative at the start.
#[cfg(test)]
mod analytic_tests {
    use std::f64::consts::PI;

    use cc_math_utils::airy::eval_airy;
    use cc_math_utils::assert_approx_eq;
    use cc_math_utils::bessel::{
        riccati_j_deriv,
        riccati_n_deriv,
    };
    use puruspe::besseljy;

    use super::*;
    use crate::single_channel::airy::AiryLogDerivative;
    use crate::single_channel::log_derivative::LogDerivative;
    use crate::single_channel::numerov::RatioNumerov;
    use crate::step_strategy::{
        ConstRefStepStrat,
        LinearRefStepStrat,
    };
    use crate::{
        Boundary,
        Direction,
    };

    struct FuncW<F>(F);

    impl<F: Fn(f64) -> f64> WFunction for FuncW<F> {
        fn value(&self, r: f64) -> f64 {
            (self.0)(r)
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Method {
        Numerov,
        LogDerivative,
        Airy,
    }

    /// Solution at the end of the propagation.
    enum Propagated {
        /// `psi'(r) / psi(r)`.
        LogDeriv { r: f64, value: f64 },
        /// `psi(r) / psi(r - dr)`.
        Ratio { r: f64, dr: f64, value: f64 },
    }

    /// Propagates from `r_start`, where the solution is `(psi, psi')`, to `r_end`.
    fn propagate(
        method: Method,
        w: &impl WFunction,
        r_start: f64,
        (value, derivative): (f64, f64),
        r_end: f64,
    ) -> Propagated {
        let boundary = Boundary {
            r_start,
            direction: Direction::Outwards,
            value,
            derivative,
        };
        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-6,
            dr_max: 1e-2,
            wave_ratio: 1000.,
        };

        let sol = match method {
            Method::Numerov => {
                let sol = RatioNumerov::new(w, step, boundary).propagate_to(r_end).clone();
                // Numerov holds the ratio of `F = (1 + dr^2 W / 12) psi`
                let f = |r: f64| 1. + sol.dr * sol.dr / 12. * w.value(r);

                return Propagated::Ratio {
                    r: sol.r,
                    dr: sol.dr,
                    value: sol.sol.0 * f(sol.r - sol.dr) / f(sol.r),
                };
            }
            Method::LogDerivative => LogDerivative::new(w, step, boundary).propagate_to(r_end).clone(),
            Method::Airy => {
                let step = LinearRefStepStrat::ErrorEstimated {
                    tolerance: 1e-10,
                    change_power: 3.,
                    dr_min: 1e-6,
                    dr_max: 1.,
                };

                AiryLogDerivative::new(w, step, boundary).propagate_to(r_end).clone()
            }
        };

        Propagated::LogDeriv {
            r: sol.r,
            value: sol.sol.0,
        }
    }

    /// Compares the propagated solution with `wave(r) = (psi, psi')`.
    fn assert_wave(propagated: Propagated, wave: impl Fn(f64) -> (f64, f64), tolerance: f64, label: &str) {
        let (value, expected) = match propagated {
            Propagated::LogDeriv { r, value } => {
                let (psi, psi_deriv) = wave(r);

                (value, psi_deriv / psi)
            }
            Propagated::Ratio { r, dr, value } => (value, wave(r).0 / wave(r - dr).0),
        };

        assert_approx_eq!(value, expected, tolerance, "{label}");
    }

    /// `W = -r` has the solution `Ai(r)`; propagation starts in the classically allowed region and
    /// crosses the turning point at `r = 0`.
    fn check_linear(method: Method, tolerance: f64) {
        let w = FuncW(|r: f64| -r);
        let airy = |r| {
            let airy = eval_airy(r);

            (airy.ai(), airy.ai_deriv())
        };

        let propagated = propagate(method, &w, -6., airy(-6.), 1.5);
        assert_wave(propagated, airy, tolerance, &format!("{method:?}"));
    }

    /// `W = k^2 - l(l + 1) / r^2` has the solution `cos(eta) j_l(kr) + sin(eta) n_l(kr)` in the
    /// Riccati-Bessel functions; compares `eta` recovered from the propagated solution, which is
    /// well conditioned also near the nodes of `psi` and `psi'`.
    fn check_free_waves(method: Method, tolerance: f64) {
        let k = 1.3;
        let (r_start, r_end) = (2., 40.);

        for l in 0..=3 {
            let w = FuncW(|r: f64| k * k - (l * (l + 1)) as f64 / (r * r));
            let riccati = |r: f64| {
                let (j, j_deriv) = riccati_j_deriv(l, k * r);
                let (n, n_deriv) = riccati_n_deriv(l, k * r);

                ((j, k * j_deriv), (n, k * n_deriv))
            };

            for eta in [0., 0.6, 2., PI / 2.] {
                let ((j, j_deriv), (n, n_deriv)) = riccati(r_start);
                let start = (eta.cos() * j + eta.sin() * n, eta.cos() * j_deriv + eta.sin() * n_deriv);

                // the solution is proportional to `cos(eta) a + sin(eta) b = 0`
                let (a, b) = match propagate(method, &w, r_start, start, r_end) {
                    Propagated::LogDeriv { r, value } => {
                        let ((j, j_deriv), (n, n_deriv)) = riccati(r);

                        (j_deriv - value * j, n_deriv - value * n)
                    }
                    Propagated::Ratio { r, dr, value } => {
                        let ((j, _), (n, _)) = riccati(r);
                        let ((j_prev, _), (n_prev, _)) = riccati(r - dr);

                        (j - value * j_prev, n - value * n_prev)
                    }
                };
                let eta_propagated = f64::atan2(-a, b);

                // `eta` is defined modulo `pi`
                let error = (eta_propagated - eta).rem_euclid(PI);
                let error = error.min(PI - error);
                assert_approx_eq!(error, 0., tolerance, "{method:?}, l = {l}, eta = {eta}");
            }
        }
    }

    /// Zero-energy s-wave in `V = -1/r^n` (`W = 1/r^n`) with a hard wall at `r0`:
    ///
    /// ```text
    /// psi(r) = sqrt(r) [Y_nu(x0) J_nu(x) - J_nu(x0) Y_nu(x)],
    /// x = beta r^(-(n - 2)/2), beta = 2 / (n - 2), nu = 1 / (n - 2), x0 = x(r0).
    /// ```
    ///
    /// Propagation starts at `1.1 r0`, where `psi` is not zero.
    fn check_power_laws(method: Method, tolerance: f64) {
        for (n, r0) in [(4, 0.2), (6, 0.3)] {
            let nu = 1. / (n - 2) as f64;
            let x = |r: f64| 2. * nu * r.powf(-1. / (2. * nu));
            let (j0, y0, _, _) = besseljy(nu, x(r0));

            let wave = |r: f64| {
                let x = x(r);
                let (j, y, j_deriv, y_deriv) = besseljy(nu, x);
                let z = y0 * j - j0 * y;
                let z_deriv = y0 * j_deriv - j0 * y_deriv;

                // d/dr [sqrt(r) Z(x)] with dx/dr = -x / (2 nu r)
                (r.sqrt() * z, (z - x / nu * z_deriv) / (2. * r.sqrt()))
            };
            let w = FuncW(|r: f64| r.powi(-n));

            for r_end in [1., 5., 30.] {
                let propagated = propagate(method, &w, 1.1 * r0, wave(1.1 * r0), r_end);
                assert_wave(propagated, wave, tolerance, &format!("{method:?}, n = {n}, r = {r_end}"));
            }
        }
    }

    #[test]
    fn test_analytic_numerov() {
        // limited by the first-order start (see todo list)
        check_linear(Method::Numerov, 1e-6);
        check_free_waves(Method::Numerov, 1e-5);
        check_power_laws(Method::Numerov, 1e-6);
    }

    #[test]
    fn test_analytic_log_derivative() {
        check_linear(Method::LogDerivative, 1e-6);
        check_free_waves(Method::LogDerivative, 1e-8);
        check_power_laws(Method::LogDerivative, 1e-9);
    }

    #[test]
    #[ignore = "todo: AiryLogDerivative is inaccurate for intermediate step sizes (see todo list)"]
    fn test_analytic_airy() {
        check_linear(Method::Airy, 1e-10);
        check_free_waves(Method::Airy, 1e-8);
        check_power_laws(Method::Airy, 1e-9);
    }

    /// The Airy propagator is exact for a linear `W` at any step size, so this should hold to
    /// rounding. It does for fixed steps 0.25-1 (~1e-13), but fails for 0.1 and 0.01.
    #[test]
    #[ignore = "todo: AiryLogDerivative is inaccurate for intermediate step sizes (see todo list)"]
    fn test_airy_linear_fixed_steps() {
        let w = FuncW(|r: f64| -r);
        let start = eval_airy(-6.);
        let end = eval_airy(1.5);

        for dr in [1., 0.25, 0.1, 0.01] {
            let boundary = Boundary {
                r_start: -6.,
                direction: Direction::Outwards,
                value: start.ai(),
                derivative: start.ai_deriv(),
            };
            let mut airy = AiryLogDerivative::new(&w, LinearRefStepStrat::Fixed { dr }, boundary);
            let sol = airy.propagate_to(1.5);

            assert_approx_eq!(sol.sol.0, end.ai_deriv() / end.ai(), 1e-10, "dr = {dr}");
        }
    }
}
