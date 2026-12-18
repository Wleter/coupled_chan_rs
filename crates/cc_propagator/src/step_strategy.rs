#[derive(Debug, Clone)]
pub enum ConstRefStepStrat {
    Fixed {
        dr: f64,
    },
    LocalWavelength {
        dr_min: f64,
        dr_max: f64,
        wave_ratio: f64,
    },
    Transitioned {
        transition_point: f64,
        before: Box<ConstRefStepStrat>,
        after: Box<ConstRefStepStrat>,
    },
}

impl ConstRefStepStrat {
    pub fn init_step(&self, r: f64) -> f64 {
        match self {
            ConstRefStepStrat::Fixed { dr } => *dr,
            ConstRefStepStrat::LocalWavelength {
                dr_min,
                dr_max: _,
                wave_ratio: _,
            } => *dr_min,
            ConstRefStepStrat::Transitioned {
                transition_point,
                before,
                after,
            } => {
                if r < *transition_point {
                    before.init_step(r)
                } else {
                    after.init_step(r)
                }
            }
        }
    }

    pub fn get_step(&self, r: f64, dr_prev: f64, local_wavelength: f64) -> f64 {
        match self {
            ConstRefStepStrat::Fixed { dr } => *dr * dr_prev.signum(),
            ConstRefStepStrat::LocalWavelength {
                dr_min,
                dr_max,
                wave_ratio,
            } => {
                let dr_new = local_wavelength / wave_ratio;
                let dr_new = dr_new.min(2.0 * dr_prev.abs());

                f64::clamp(dr_new, *dr_min, *dr_max) * dr_prev.signum()
            }
            ConstRefStepStrat::Transitioned {
                transition_point,
                before,
                after,
            } => {
                if r < *transition_point {
                    before.get_step(r, dr_prev, local_wavelength)
                } else {
                    after.get_step(r, dr_prev, local_wavelength)
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum LinearRefStepStrat {
    Fixed {
        dr: f64,
    },
    ErrorEstimated {
        /// Allowed phase error per radian of phase of each term of [`AiryStepErrors`].
        ///
        /// Dimensionless; the phase error accumulated over a propagation is within about
        /// `tolerance ∫ q dr`, with the local wave number `q`.
        tolerance: f64,
        dr_min: f64,
        dr_max: f64,
        /// Whether to shrink steps towards `r = 0` by `(|r + dr| / |r|)^3`.
        ///
        /// The error estimate uses derivatives of `W` from the previous step, so it lags behind a
        /// potential that steepens towards the origin, such as the short-range wall of atomic and
        /// molecular potentials (`W'' ~ r^-(n + 2)` for `r^-n`).
        damp_towards_origin: bool,
    },
    Transitioned {
        transition_point: f64,
        before: Box<LinearRefStepStrat>,
        after: Box<LinearRefStepStrat>,
    },
}

impl LinearRefStepStrat {
    pub fn init_step(&self, r: f64) -> f64 {
        match self {
            LinearRefStepStrat::Fixed { dr } => *dr,
            LinearRefStepStrat::ErrorEstimated {
                tolerance: _,
                dr_min,
                dr_max: _,
                damp_towards_origin: _,
            } => *dr_min,
            LinearRefStepStrat::Transitioned {
                transition_point,
                before,
                after,
            } => {
                if r < *transition_point {
                    before.init_step(r)
                } else {
                    after.init_step(r)
                }
            }
        }
    }

    /// Returns the step after the step `dr_prev` that ended at `r`, with the sign of `dr_prev`.
    ///
    /// `allowed_step(tolerance)` gives the largest step whose estimated error is within
    /// `tolerance`, usually [`AiryStepErrors::largest_step`]; it is called only for
    /// `ErrorEstimated`, which grows the step at most twofold per step.
    pub fn get_step(&self, r: f64, dr_prev: f64, allowed_step: impl FnOnce(f64) -> f64) -> f64 {
        match self {
            LinearRefStepStrat::Fixed { dr } => *dr * dr_prev.signum(),
            LinearRefStepStrat::ErrorEstimated {
                tolerance,
                dr_min,
                dr_max,
                damp_towards_origin,
            } => {
                let mut factor = allowed_step(*tolerance) / dr_prev.abs();
                if *damp_towards_origin {
                    // `|r + dr| / |r|` for steps towards the origin, 1 away from it and 0 across it
                    factor *= (1. + dr_prev / r).clamp(0., 1.).powi(3)
                }
                let factor = f64::min(2., factor);

                f64::clamp(dr_prev.abs() * factor, *dr_min, *dr_max) * dr_prev.signum()
            }
            LinearRefStepStrat::Transitioned {
                transition_point,
                before,
                after,
            } => {
                if r < *transition_point {
                    before.get_step(r, dr_prev, allowed_step)
                } else {
                    after.get_step(r, dr_prev, allowed_step)
                }
            }
        }
    }
}

/// Estimated phase errors per radian of phase of a step of the Airy propagators, kept per term
/// so that they can be monitored.
///
/// A step of length `h` solves `ψ'' + W ψ = 0` exactly for a reference that is diagonal in the
/// basis diagonalising `W` in the middle of the step and linear in `x = r - r_mid`, matching `W`
/// at the Gauss points `x = ±h / (2√3)`. First-order perturbation theory with local solutions of
/// wave number `q` bounds the phase error that the residual `U = W - W_ref` causes in the step;
/// dividing it by the phase `q h` of the step gives the error per radian. A step strategy that
/// keeps it within `tolerance` keeps the phase error accumulated over the propagation within
/// about `tolerance ∫ q dr`.
///
/// The residual has two parts, each with its own error:
///
/// - [`curvature`](Self::curvature): `U_ii ≈ W''_ii (x² - h² / 12) / 2` within the channels,
///   estimated as `5 |W''| h³ / (576 k)`, with `|W''|` and `k = sqrt|W|` averaged over the
///   channels. See [Curvature error](#curvature-error).
/// - [`coupling`](Self::coupling): `U_ij ≈ W'_ij x` between the channels `i` and `j`, which the
///   reference leaves out, estimated as the largest `|W'_ij| max(q_i, q_j) h² / (12 q_i q_j)` over
///   the pairs, with the local wave numbers `q_i` and `q_j`. It is the sum-frequency part `∫ x
///   sin((q_i + q_j) x) dx ≈ (q_i + q_j) h³ / 12` of the mixing amplitude, with `(q_i + q_j) / 2 ≤
///   max(q_i, q_j)`, divided by `sqrt(q_i q_j)` and the phase. For equal `q` it is the
///   log-derivative error `q W'_ij h³ / 12` of M. H. Alexander, "Hybrid quantum scattering
///   algorithms for long-range potentials", converted to phase (divided by `q`) and per radian
///   (divided by `q h`).
///
/// # Curvature error
///
/// The phase error of a step in a channel is `δφ = -(1 / q) ∫ U sin²(q x + φ) dx`, with the phase
/// `φ` of the solution in the middle of the step. The Gauss points make `∫ U dx = 0` for a residual
/// up to cubic in `x`, so only the change of `sin²` over the step counts, and `|sin²(q x + φ) -
/// sin²φ| ≤ q |x|` gives
///
/// `|δφ| ≤ ∫ |U| |x| dx = |W''| / 2 ∫ |x| |x² - h² / 12| dx = 5 |W''| h⁴ / 576`,
///
/// or `5 |W''| h³ / (576 q)` per radian. The leading term of the expansion in `q h`, `|W''| q h⁵ /
/// 360` per step, is smaller, but it relies on the even residual cancelling against the odd part
/// of `sin²`; the odd residual `W''' (x³ - x h² / 12) / 6` does not cancel and adds `|W'''| h⁵ /
/// 1080`, which dominates where `q r < 1`, for example in the zero-energy tail of a power-law
/// potential (inward propagations there exceeded the tolerance 4–12 times with the leading term).
/// The bound above covers that odd term while `h |W''' / W''| ≤ 9`, i.e. while `W''` changes
/// less than about ninefold within the step, and the even term up to `q h ≈ 3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiryStepErrors {
    step: f64,
    curvature: f64,
    coupling: f64,
}

impl AiryStepErrors {
    /// Errors of a step of length `step` without any residual.
    pub fn new(step: f64) -> Self {
        Self {
            step,
            curvature: 0.,
            coupling: 0.,
        }
    }

    /// Sets the curvature error from the second derivative `w_dderiv` of `W` and the wave number
    /// `k`, both averaged over the channels. A vanishing `w_dderiv` gives no error, also for
    /// `k = 0`.
    pub fn set_curvature(&mut self, w_dderiv: f64, k: f64) {
        self.curvature = if w_dderiv == 0. {
            0.
        } else {
            (5. * w_dderiv * self.step.powi(3) / (576. * k)).abs()
        };
    }

    /// Includes the coupling error of the coupling `w_deriv` (`W'_ij` in the local basis) of two
    /// channels with the local wave numbers `q_i` and `q_j`. A vanishing `w_deriv` gives no
    /// error.
    pub fn add_pair(&mut self, w_deriv: f64, q_i: f64, q_j: f64) {
        if w_deriv == 0. {
            return;
        }
        let error = (w_deriv * q_i.max(q_j) * self.step * self.step / (12. * q_i * q_j)).abs();

        self.coupling = self.coupling.max(error);
    }

    /// Length of the step, with its sign.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Error per radian from the curvature of `W` within the channels, scaling as `h³`.
    pub fn curvature(&self) -> f64 {
        self.curvature
    }

    /// Error per radian from the coupling of the channels by `W'`, scaling as `h²`.
    pub fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Largest step whose errors are within `tolerance`, infinite without errors.
    pub fn largest_step(&self, tolerance: f64) -> f64 {
        let factor = |error: f64, power: f64| (tolerance / error).powf(1. / power);

        self.step.abs() * f64::min(factor(self.curvature, 3.), factor(self.coupling, 2.))
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;

    /// `Transitioned` uses `before` below the transition point and `after` from it on, in both
    /// directions of propagation.
    #[test]
    fn test_const_ref_transitioned() {
        let step = ConstRefStepStrat::Transitioned {
            transition_point: 5.,
            before: Box::new(ConstRefStepStrat::Fixed { dr: 0.1 }),
            after: Box::new(ConstRefStepStrat::LocalWavelength {
                dr_min: 1e-3,
                dr_max: 1.,
                wave_ratio: 10.,
            }),
        };

        assert_eq!(step.init_step(4.9), 0.1);
        assert_eq!(step.init_step(5.), 1e-3);
        for sign in [1., -1.] {
            assert_eq!(step.get_step(4.9, sign * 0.2, 3.), sign * 0.1);
            // wavelength / wave_ratio, below the doubled previous step
            assert_eq!(step.get_step(5., sign * 0.2, 3.), sign * 0.3);
        }
    }

    /// As [`test_const_ref_transitioned`]; the error-estimated step follows the allowed step up to
    /// twice the previous one.
    #[test]
    fn test_linear_ref_transitioned() {
        let step = LinearRefStepStrat::Transitioned {
            transition_point: 5.,
            before: Box::new(LinearRefStepStrat::Fixed { dr: 0.5 }),
            after: Box::new(LinearRefStepStrat::ErrorEstimated {
                tolerance: 1e-6,
                dr_min: 1e-3,
                dr_max: 1.,
                damp_towards_origin: false,
            }),
        };

        assert_eq!(step.init_step(4.9), 0.5);
        assert_eq!(step.init_step(5.), 1e-3);
        for sign in [1., -1.] {
            assert_eq!(step.get_step(4.9, sign * 0.2, |_| 0.3), sign * 0.5);
            assert_eq!(step.get_step(6., sign * 0.2, |_| 0.3), sign * 0.3);
            assert_eq!(step.get_step(6., sign * 0.2, |_| f64::INFINITY), sign * 0.4);
            assert_eq!(step.get_step(6., sign * 0.2, |_| 0.), sign * 1e-3);
        }
    }

    /// With the allowed step equal to the previous one the error-estimated step keeps its length;
    /// the damping shrinks it by `(|r + dr| / |r|)^3` towards the origin on either side, down to
    /// `dr_min` for a step across it, and leaves steps away from the origin unchanged.
    #[test]
    fn test_linear_ref_damp_towards_origin() {
        let (dr, dr_min): (f64, f64) = (0.1, 1e-3);
        let step = |damp_towards_origin| LinearRefStepStrat::ErrorEstimated {
            tolerance: 1e-6,
            dr_min,
            dr_max: 1.,
            damp_towards_origin,
        };
        let damped = dr * (1.9_f64 / 2.).powi(3);

        // (r, dr, damped step)
        let cases = [
            (2., -dr, -damped),
            (-2., dr, damped),
            (2., dr, dr),
            (-2., -dr, -dr),
            (0.05, -dr, -dr_min),
            (-0.05, dr, dr_min),
        ];
        for (r, dr_prev, expected) in cases {
            let damped = step(true).get_step(r, dr_prev, |_| dr);
            let undamped = step(false).get_step(r, dr_prev, |_| dr);

            assert_approx_eq!(damped, expected, 1e-14, "r = {r}, dr = {dr_prev}");
            assert_approx_eq!(undamped, dr_prev, 1e-14, "r = {r}, dr = {dr_prev}");
        }
    }

    /// Errors of a step from given derivatives: `5 |W''| h³ / (576 k)` for the curvature and the
    /// largest `|W'_ij| max(q_i, q_j) h² / (12 q_i q_j)` over the pairs for the coupling, in either
    /// direction; vanishing derivatives give no error, also for `k = 0`.
    #[test]
    fn test_airy_step_errors() {
        for h in [0.1, -0.1] {
            let mut errors = AiryStepErrors::new(h);
            errors.set_curvature(-120., 2.);
            errors.add_pair(-3., 1., 4.);
            errors.add_pair(1., 1., 1.);
            errors.add_pair(0., 0., 0.);

            assert_eq!(errors.step(), h);
            assert_approx_eq!(errors.curvature(), 5. * 120. * 1e-3 / (576. * 2.), 1e-14, "h = {h}");
            assert_approx_eq!(errors.coupling(), 2.5e-3, 1e-14, "h = {h}");

            let mut errors = AiryStepErrors::new(h);
            errors.set_curvature(0., 0.);
            assert_eq!((errors.curvature(), errors.coupling()), (0., 0.));
            assert_eq!(errors.largest_step(1e-6), f64::INFINITY);
        }
    }

    /// At the largest step the larger of the two errors, recomputed for that step from the same
    /// derivatives, equals the tolerance, whichever term limits the step.
    #[test]
    fn test_airy_step_errors_largest_step() {
        let tolerance = 1e-6;
        let errors_at = |h: f64, w_dderiv: f64, w_deriv: f64| {
            let mut errors = AiryStepErrors::new(h);
            errors.set_curvature(w_dderiv, 2.);
            errors.add_pair(w_deriv, 1., 4.);
            errors
        };

        // (W'', W'_ij): curvature only, coupling only, both
        for (w_dderiv, w_deriv) in [(1., 0.), (0., 1.), (1e3, 1e-2), (1e-2, 1e3)] {
            let h = errors_at(-0.1, w_dderiv, w_deriv).largest_step(tolerance);
            let errors = errors_at(h, w_dderiv, w_deriv);

            let worst = f64::max(errors.curvature(), errors.coupling());
            assert_approx_eq!(worst, tolerance, 1e-12, "W'' = {w_dderiv}, W' = {w_deriv}");
        }
    }
}
