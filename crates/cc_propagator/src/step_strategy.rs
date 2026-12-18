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
        tolerance: f64,
        change_power: f64,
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
                change_power: _,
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

    pub fn get_step(
        &self,
        r: f64,
        dr_prev: f64,
        average_wave_vector: f64,
        w_deriv_off_estimate: f64,
        w_dderiv_estimate: Option<f64>,
    ) -> f64 {
        match self {
            LinearRefStepStrat::Fixed { dr } => *dr * dr_prev.signum(),
            LinearRefStepStrat::ErrorEstimated {
                tolerance,
                change_power,
                dr_min,
                dr_max,
                damp_towards_origin,
            } => {
                let error_deriv_off = (average_wave_vector * w_deriv_off_estimate * dr_prev.powi(3) / 12.).abs();
                let error = if let Some(w_dderiv_estimate) = w_dderiv_estimate {
                    let error_dderiv = (w_dderiv_estimate * dr_prev.powi(3) / 12.).abs();

                    f64::max(error_dderiv, error_deriv_off)
                } else {
                    error_deriv_off
                };

                // add average_wave_vector to the factor compared to molscat implementation/airy-log
                // derivative paper, this is to make tolerance dimensionless,
                // error estimates the log-derivative difference from the exact
                // thus we normalize it by the average_wave_vector,
                // this is partially motivated because what we ultimately care
                // is the phase-shift (which is related by the wave-vectors) not the log-derivative
                // matrix itself. todo! possibly check if maximum wave_vector is
                // more appropriate
                let mut factor = (tolerance * average_wave_vector / error).powf(1. / change_power);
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
                    before.get_step(r, dr_prev, average_wave_vector, w_deriv_off_estimate, w_dderiv_estimate)
                } else {
                    after.get_step(r, dr_prev, average_wave_vector, w_deriv_off_estimate, w_dderiv_estimate)
                }
            }
        }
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

    /// As [`test_const_ref_transitioned`]; with vanishing derivative estimates the error-estimated
    /// step doubles.
    #[test]
    fn test_linear_ref_transitioned() {
        let step = LinearRefStepStrat::Transitioned {
            transition_point: 5.,
            before: Box::new(LinearRefStepStrat::Fixed { dr: 0.5 }),
            after: Box::new(LinearRefStepStrat::ErrorEstimated {
                tolerance: 1e-6,
                change_power: 3.,
                dr_min: 1e-3,
                dr_max: 1.,
                damp_towards_origin: false,
            }),
        };

        assert_eq!(step.init_step(4.9), 0.5);
        assert_eq!(step.init_step(5.), 1e-3);
        for sign in [1., -1.] {
            assert_eq!(step.get_step(4.9, sign * 0.2, 1., 0., None), sign * 0.5);
            assert_eq!(step.get_step(6., sign * 0.2, 1., 0., Some(0.)), sign * 0.4);
        }
    }

    /// With `W'' dr³ / 12 = tolerance` the error-estimated step keeps its length; the damping
    /// shrinks it by `(|r + dr| / |r|)^3` towards the origin on either side, down to `dr_min` for
    /// a step across it, and leaves steps away from the origin unchanged.
    #[test]
    fn test_linear_ref_damp_towards_origin() {
        let (tolerance, dr, dr_min): (f64, f64, f64) = (1e-6, 0.1, 1e-3);
        let w_dderiv = 12. * tolerance / dr.powi(3);
        let step = |damp_towards_origin| LinearRefStepStrat::ErrorEstimated {
            tolerance,
            change_power: 3.,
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
            let damped = step(true).get_step(r, dr_prev, 1., 0., Some(w_dderiv));
            let undamped = step(false).get_step(r, dr_prev, 1., 0., Some(w_dderiv));

            assert_approx_eq!(damped, expected, 1e-14, "r = {r}, dr = {dr_prev}");
            assert_approx_eq!(undamped, dr_prev, 1e-14, "r = {r}, dr = {dr_prev}");
        }
    }
}
