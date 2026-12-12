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
