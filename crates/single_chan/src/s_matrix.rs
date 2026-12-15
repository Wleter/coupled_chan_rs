use std::f64::consts::PI;

use cc_math_utils::bessel::{
    riccati_j,
    riccati_j_deriv,
    riccati_n,
    riccati_n_deriv,
};
use cc_propagator::single_channel::WFunction;
use cc_propagator::{
    LogDeriv,
    Ratio,
    Solution,
};
use num_complex::Complex64;

use crate::interaction::{
    AsymptoteDep,
    CollisionWFunction,
    Interaction,
};

#[derive(Debug, Clone, Copy)]
pub struct SValue {
    pub value: Complex64,
    pub momentum: f64,
}

impl SValue {
    pub fn from_ratio(sol: &Solution<Ratio<f64>>, w_function: &CollisionWFunction<impl Interaction>) -> Self {
        if let Err(err) = scattering_suitable(w_function.interaction_asymptote_dep())
            && let ScatteringSuitable::WrongDependence = err
        {
            panic!("{err}")
        }

        let r_last = sol.r;
        let r_prev_last = sol.r - sol.dr;

        let f_last = 1. + sol.dr * sol.dr / 12. * w_function.value(r_last);
        let f_prev_last = 1. + sol.dr * sol.dr / 12. * w_function.value(r_prev_last);

        let wave_ratio = 1. / f_last * sol.sol.0 * f_prev_last;

        let asymptote = w_function.value_interaction(r_last);
        let l = w_function.l();

        let momentum = asymptote.sqrt();
        if momentum.is_nan() {
            panic!("propagated in closed channel");
        }

        let j_last = riccati_j(l, momentum * r_last);
        let j_prev_last = riccati_j(l, momentum * r_prev_last);
        let n_last = riccati_n(l, momentum * r_last);
        let n_prev_last = riccati_n(l, momentum * r_prev_last);

        let s_matrix = s_from_k_parts(wave_ratio * j_prev_last - j_last, wave_ratio * n_prev_last - n_last);

        SValue {
            value: s_matrix,
            momentum,
        }
    }

    pub fn from_log_deriv(sol: &Solution<LogDeriv<f64>>, w_function: &CollisionWFunction<impl Interaction>) -> Self {
        if let Err(err) = scattering_suitable(w_function.interaction_asymptote_dep())
            && let ScatteringSuitable::WrongDependence = err
        {
            panic!("{err}")
        }

        let r = sol.r;
        let log_deriv = sol.sol.0;

        let red_asymptote = w_function.value_interaction(r);
        let l = w_function.l();

        let momentum = red_asymptote.sqrt();
        if momentum.is_nan() {
            panic!("propagated in closed channel");
        }

        let (j, j_deriv) = riccati_j_deriv(l, momentum * r);
        let j = j / momentum.sqrt();
        let j_deriv = j_deriv * momentum.sqrt();

        let (n, n_deriv) = riccati_n_deriv(l, momentum * r);
        let n_deriv = n_deriv * momentum.sqrt();
        let n = n / momentum.sqrt();

        let s_matrix = s_from_k_parts(log_deriv * j - j_deriv, log_deriv * n - n_deriv);

        SValue {
            value: s_matrix,
            momentum,
        }
    }

    pub fn scattering_length(&self) -> Complex64 {
        1.0 / Complex64::new(0.0, self.momentum) * (1.0 - self.value) / (1.0 + self.value)
    }

    pub fn elastic_cross_sect(&self) -> f64 {
        PI / self.momentum.powi(2) * (1.0 - self.value).norm_sqr()
    }
}

/// Returns `S = (1 + iK) / (1 - iK)` for `K = -a / b`, written as `(b - ia) / (b + ia)` so that
/// `K = ±∞` (`b = 0`) gives `S = -1` instead of NaN.
fn s_from_k_parts(a: f64, b: f64) -> Complex64 {
    Complex64::new(b, -a) / Complex64::new(b, a)
}

#[derive(Debug, Clone, Copy)]
pub enum ScatteringSuitable {
    WrongDependence,
    UnknownSuitability,
}

impl std::fmt::Display for ScatteringSuitable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScatteringSuitable::WrongDependence => write!(f, "Interaction is not suitable for scattering calculation"),
            ScatteringSuitable::UnknownSuitability => write!(f, "Could not check for suitability for scattering"),
        }
    }
}

impl std::error::Error for ScatteringSuitable {}

pub fn scattering_suitable(dep: AsymptoteDep) -> Result<(), ScatteringSuitable> {
    match dep {
        AsymptoteDep::Const => Ok(()),
        AsymptoteDep::ExpVanishing => Ok(()),
        AsymptoteDep::PowerLawVanishing(x) if x > 2 => Ok(()),
        AsymptoteDep::Growing => Err(ScatteringSuitable::WrongDependence),
        AsymptoteDep::Unknown => Err(ScatteringSuitable::UnknownSuitability),
        _ => Err(ScatteringSuitable::WrongDependence),
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::interaction::NullInteraction;
    use crate::interaction::dispersion::PowerLaw;

    /// Two partners with `2m = 1`, so that `W = E - V - l(l + 1) / r^2`.
    const MASS: f64 = 0.5;

    #[test]
    fn test_observables() {
        let (phase_shift, momentum): (f64, f64) = (0.3, 0.7);
        let s = SValue {
            value: Complex64::from_polar(1., 2. * phase_shift),
            momentum,
        };

        let scattering_length = s.scattering_length();
        assert_approx_eq!(scattering_length.re, -phase_shift.tan() / momentum, 1e-14);
        assert_approx_eq!(scattering_length.im, 0., 1e-15);
        assert_approx_eq!(
            s.elastic_cross_sect(),
            4. * PI * phase_shift.sin().powi(2) / momentum.powi(2),
            1e-14
        );
    }

    #[test]
    fn test_scattering_suitable() {
        use AsymptoteDep::*;

        for dep in [Const, ExpVanishing, PowerLawVanishing(3), PowerLawVanishing(6)] {
            assert!(scattering_suitable(dep).is_ok(), "{dep:?}");
        }
        for dep in [PowerLawVanishing(1), PowerLawVanishing(2), Growing, Other] {
            assert!(
                matches!(scattering_suitable(dep), Err(ScatteringSuitable::WrongDependence)),
                "{dep:?}"
            );
        }
        assert!(matches!(
            scattering_suitable(Unknown),
            Err(ScatteringSuitable::UnknownSuitability)
        ));
    }

    /// A free wave `cos(eta) j_l(kr) + sin(eta) n_l(kr)` has `K = tan(eta)`, so `S = e^(2i eta)`.
    /// The solutions are built from the exact wave, so this checks the extraction alone.
    ///
    /// Cases: `2m = 1` with `V = 0`; another mass with a constant offset `V0`, so that
    /// `k = sqrt(2m (E - V0))` is checked; the same with an inward step (`dr < 0`).
    #[test]
    fn test_s_value_free_waves() {
        use cc_math_utils::bessel::{
            riccati_j_deriv,
            riccati_n_deriv,
        };

        let momentum = 1.3;
        let r = 40.;

        for (mass, v0, dr) in [(MASS, 0., 0.01), (1.7, 0.4, 0.01), (1.7, 0.4, -0.01)] {
            for l in 0..=3 {
                let energy = momentum * momentum / (2. * mass) + v0;
                let w = CollisionWFunction::new(PowerLaw::new(v0, 0), mass, energy, l);

                for eta in [0., 0.6, 2., PI / 2.] {
                    let wave = |r: f64| {
                        let (j, j_deriv) = riccati_j_deriv(l, momentum * r);
                        let (n, n_deriv) = riccati_n_deriv(l, momentum * r);

                        (
                            eta.cos() * j + eta.sin() * n,
                            momentum * (eta.cos() * j_deriv + eta.sin() * n_deriv),
                        )
                    };
                    let (value, derivative) = wave(r);
                    let log_deriv = Solution {
                        r,
                        dr,
                        sol: LogDeriv(derivative / value),
                    };
                    // Numerov holds the ratio of `F = (1 + dr^2 W / 12) psi`
                    let f = |r: f64| 1. + dr * dr / 12. * w.value(r);
                    let ratio = Solution {
                        r,
                        dr,
                        sol: Ratio(value * f(r) / (wave(r - dr).0 * f(r - dr))),
                    };

                    let expected = Complex64::from_polar(1., 2. * eta);
                    for (name, s) in [
                        ("log-derivative", SValue::from_log_deriv(&log_deriv, &w)),
                        ("ratio", SValue::from_ratio(&ratio, &w)),
                    ] {
                        let case = format!("{name}, mass = {mass}, dr = {dr}, l = {l}, eta = {eta}");
                        assert_approx_eq!(s.momentum, momentum, 1e-14, "{case}");
                        // |S| = 1, so the absolute difference is also the relative one
                        let error = (s.value - expected).norm();
                        assert_approx_eq!(error, 0., 1e-10, "{case}");
                    }
                }
            }
        }
    }

    /// An `Unknown` asymptote is allowed and gives the same result as a known one.
    #[test]
    fn test_unknown_asymptote() {
        use crate::interaction::func_potential::FuncPotential;

        let known = CollisionWFunction::new(NullInteraction, MASS, 1., 1);
        let unknown = CollisionWFunction::new(FuncPotential::new_unknown(|_| 0.), MASS, 1., 1);
        let log_deriv = Solution {
            r: 10.,
            dr: 0.01,
            sol: LogDeriv(0.3),
        };
        let ratio = Solution {
            r: 10.,
            dr: 0.01,
            sol: Ratio(1.02),
        };

        let s_known = SValue::from_log_deriv(&log_deriv, &known);
        let s_unknown = SValue::from_log_deriv(&log_deriv, &unknown);
        assert_eq!(s_unknown.value, s_known.value);
        assert_eq!(s_unknown.momentum, s_known.momentum);

        let s_known = SValue::from_ratio(&ratio, &known);
        let s_unknown = SValue::from_ratio(&ratio, &unknown);
        assert_eq!(s_unknown.value, s_known.value);
        assert_eq!(s_unknown.momentum, s_known.momentum);
    }

    #[test]
    #[should_panic(expected = "propagated in closed channel")]
    fn test_closed_channel() {
        let w = CollisionWFunction::new(NullInteraction, MASS, -1., 0);
        let sol = Solution {
            r: 10.,
            dr: 0.01,
            sol: LogDeriv(1.),
        };

        SValue::from_log_deriv(&sol, &w);
    }

    #[test]
    #[should_panic(expected = "Interaction is not suitable for scattering calculation")]
    fn test_growing_interaction() {
        let w = CollisionWFunction::new(PowerLaw::new(1., 2), MASS, 1., 0);
        let sol = Solution {
            r: 10.,
            dr: 0.01,
            sol: Ratio(1.),
        };

        SValue::from_ratio(&sol, &w);
    }
}
