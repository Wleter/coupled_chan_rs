pub mod airy;
pub mod diabatic_log_derivative;
pub mod numerov;
pub mod quasiadiabatic_log_derivative;

use std::f64::consts::PI;

use faer::linalg::solvers::DenseSolveCore;
use faer::{
    ColRef,
    Mat,
};

use crate::{
    LogDeriv,
    Propagator,
    WaveStorage,
    WithConnectionWatcher,
    WithNodeCount,
};

// todo! make everything generic on matrix backend
pub type Matrix = Mat<f64>;

pub trait LogDerivativePropagator<'a>:
    Propagator<LogDeriv<Matrix>> + WithNodeCount + WithConnectionWatcher<'a, Matrix>
{
}
impl<'a, T: Propagator<LogDeriv<Matrix>> + WithNodeCount + WithConnectionWatcher<'a, Matrix>> LogDerivativePropagator<'a>
    for T
{
}

/// Trait for representing W matrix
/// in an equation y''(x) + W(x) y(x) = 0
pub trait WMatrix<E> {
    fn size(&self) -> usize;
    fn value_inplace(&self, r: f64, value: &mut Mat<E>);
}

#[inline]
fn local_wavelength(red_coupling: &Mat<f64>) -> f64 {
    let max_g_val = red_coupling
        .diagonal()
        .column_vector()
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();

    2. * PI / max_g_val.abs().sqrt()
}

impl WaveStorage<Mat<f64>> {
    /// Reconstructs the wavefunction at the stored radii.
    ///
    /// `wave_init` is the wavefunction at the first stored radius, or at the last one if
    /// `last_first` is `true`. Returns the radii and the values, ordered starting from that radius.
    pub fn reconstruct(&self, wave_init: ColRef<f64>, last_first: bool) -> (Vec<f64>, Vec<Vec<f64>>) {
        if self.rs.is_empty() {
            return (vec![], vec![]);
        }

        let mut values = Vec::with_capacity(self.connections.len());
        let mut wave_recent = wave_init.cloned();

        values.push(wave_init.iter().copied().collect());
        let rs = if last_first {
            for c in self.connections.iter().skip(1).rev() {
                wave_recent = c * wave_recent;
                values.push(wave_recent.iter().copied().collect())
            }

            self.rs.iter().rev().copied().collect()
        } else {
            for c in self.connections.iter().skip(1) {
                // todo! can make it faster if it is slow
                wave_recent = c.partial_piv_lu().inverse() * wave_recent;
                values.push(wave_recent.iter().copied().collect())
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
    use faer::{
        Col,
        col,
        mat,
    };

    use crate::multi_channel::airy::AiryLogDerivative;
    use crate::multi_channel::diabatic_log_derivative::{
        JohnsonLogDerivative,
        ManolopoulosLogDerivative,
    };
    use crate::multi_channel::numerov::RatioNumerov;
    use crate::multi_channel::quasiadiabatic_log_derivative::QuasiAdiabaticLogDerivative;
    use crate::step_strategy::{
        ConstRefStepStrat,
        LinearRefStepStrat,
    };
    use crate::test_utils::propagate_recorded;
    use crate::{
        Boundary,
        Direction,
        Ratio,
        Solution,
    };

    use super::*;

    struct SingleValue(Matrix);

    impl WMatrix<f64> for SingleValue {
        fn size(&self) -> usize {
            assert_eq!(
                self.0.nrows(),
                self.0.ncols(),
                "mismatch of number of rows and cols in WMatrix"
            );

            self.0.nrows()
        }

        fn value_inplace(&self, _r: f64, value: &mut Matrix) {
            value.copy_from(&self.0);
        }
    }

    // `W = U diag(K1^2, K2^2) U^T` with `U` a 45° rotation, so the channels are coupled. With the
    // boundary below, the exact solution is `U diag(cos(K1 r), cos(K2 r)) U^T`.
    const K1: f64 = 5.;
    const K2: f64 = 9.;
    /// Propagation ends, chosen away from the nodes of `cos(K1 r)`.
    const R_ENDS: [f64; 2] = [PI / (3. * K1), 2. * PI / (3. * K1)];

    fn rotation() -> Matrix {
        mat![[1., 1.], [-1., 1.]] / f64::sqrt(2.)
    }

    /// Returns `U diag(f(K1), f(K2)) U^T`.
    fn rotated(f: impl Fn(f64) -> f64) -> Matrix {
        let u = rotation();
        &u * mat![[f(K1), 0.], [0., f(K2)]] * u.transpose()
    }

    fn w_matrix() -> SingleValue {
        SingleValue(rotated(|k| k * k))
    }

    fn boundary(direction: Direction) -> Boundary<Matrix> {
        Boundary {
            r_start: 0.,
            direction,
            value: mat![[1., 0.], [0., 1.]],
            derivative: mat![[0., 0.], [0., 0.]],
        }
    }

    /// Exact wavefunction in the `K1` eigenchannel.
    fn wave(r: f64) -> Col<f64> {
        rotation() * col![f64::cos(K1 * r), 0.]
    }

    /// Reconstructs the wavefunction in both directions and checks the far end against [`wave`].
    fn assert_wave(storage: &WaveStorage<Matrix>, err: f64) {
        for last_first in [false, true] {
            let r_init = if last_first {
                *storage.rs.last().unwrap()
            } else {
                storage.rs[0]
            };
            let (rs, values) = storage.reconstruct(wave(r_init).as_ref(), last_first);

            let expected: Vec<f64> = wave(*rs.last().unwrap()).iter().copied().collect();
            assert_approx_eq!(iter => expected, values.last().unwrap(), err);
        }
    }

    /// Checks the diagonal of the Numerov ratio; the off-diagonal elements are a small difference
    /// of the eigenchannel ratios and too sensitive for a relative comparison.
    fn assert_numerov_ratio(sol: &Solution<Ratio<Matrix>>) {
        let expected = rotated(|k| f64::cos(k * sol.r) / f64::cos(k * (sol.r - sol.dr)));

        assert_approx_eq!(expected[(0, 0)], sol.sol.0[(0, 0)], 1e-4);
        assert_approx_eq!(expected[(1, 1)], sol.sol.0[(1, 1)], 1e-4);
    }

    fn assert_log_deriv(sol: &Solution<LogDeriv<Matrix>>, storage: &WaveStorage<Matrix>) {
        assert_approx_eq!(mat => rotated(|k| -k * f64::tan(k * sol.r)), sol.sol.0, 1e-4);
        assert_wave(storage, 1e-4);
    }

    #[test]
    pub fn test_multi_chan_numerov() {
        let w_matrix = w_matrix();

        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let numerov = RatioNumerov::new(
                &w_matrix,
                ConstRefStepStrat::Fixed { dr: 1e-4 },
                boundary(Direction::Outwards),
            );
            let sol = propagate_recorded(numerov, &mut storage, r);

            assert_numerov_ratio(&sol);
            assert_wave(&storage, 1e-3);
        }
    }

    #[test]
    pub fn test_multi_chan_numerov_inwards() {
        let w_matrix = w_matrix();
        // the step doubles from `dr_min` until doubling would exceed `wavelength / wave_ratio`
        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-5,
            dr_max: 1e-3,
            wave_ratio: 1000.,
        };
        let mut numerov = RatioNumerov::new(&w_matrix, step, boundary(Direction::Inwards));

        let sol = numerov.propagate_to(-R_ENDS[0]);
        assert_approx_eq!(sol.dr, -6.4e-4, 1e-10);
        assert_numerov_ratio(sol);
    }

    /// The tests above have constant `W`, under which the `f` factors of the Numerov connection
    /// cancel; with varying `W` the single- and multi-channel versions must still agree.
    #[test]
    pub fn test_numerov_single_multi_wave_agree() {
        use crate::single_channel::WFunction;
        use crate::single_channel::numerov::RatioNumerov as SingleRatioNumerov;

        // W = k^2 - l (l + 1) / r^2 for k = 5, l = 1
        struct Centrifugal;

        impl WFunction for Centrifugal {
            fn value(&self, r: f64) -> f64 {
                25. - 2. / (r * r)
            }
        }

        impl WMatrix<f64> for Centrifugal {
            fn size(&self) -> usize {
                1
            }

            fn value_inplace(&self, r: f64, value: &mut Matrix) {
                value[(0, 0)] = WFunction::value(self, r)
            }
        }

        let step = ConstRefStepStrat::Fixed { dr: 1e-2 };

        let boundary_single = Boundary {
            r_start: 1.,
            direction: Direction::Outwards,
            value: 1.,
            derivative: 0.,
        };
        let mut storage_single = WaveStorage::default();
        let numerov = SingleRatioNumerov::new(&Centrifugal, step.clone(), boundary_single);
        propagate_recorded(numerov, &mut storage_single, 3.);

        let boundary_multi = Boundary {
            r_start: 1.,
            direction: Direction::Outwards,
            value: mat![[1.]],
            derivative: mat![[0.]],
        };
        let mut storage_multi = WaveStorage::default();
        let numerov = RatioNumerov::new(&Centrifugal, step, boundary_multi);
        propagate_recorded(numerov, &mut storage_multi, 3.);

        let (_, wave_single) = storage_single.reconstruct(1., false);
        let (_, wave_multi) = storage_multi.reconstruct(col![1.].as_ref(), false);
        let wave_multi: Vec<f64> = wave_multi.iter().map(|w| w[0]).collect();

        assert_approx_eq!(iter => wave_single, wave_multi, 1e-10);
    }

    #[test]
    pub fn test_multi_chan_log_derivative_johnson() {
        let w_matrix = w_matrix();

        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator = JohnsonLogDerivative::new(
                &w_matrix,
                ConstRefStepStrat::Fixed { dr: 1e-3 },
                boundary(Direction::Outwards),
            );
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }

    #[test]
    pub fn test_multi_chan_log_derivative_manolopoulos() {
        let w_matrix = w_matrix();

        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator = ManolopoulosLogDerivative::new(
                &w_matrix,
                ConstRefStepStrat::Fixed { dr: 1e-3 },
                boundary(Direction::Outwards),
            );
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }

    #[test]
    pub fn test_multi_chan_quasi_adiabatic_log_derivative() {
        let w_matrix = w_matrix();

        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator = QuasiAdiabaticLogDerivative::new(
                &w_matrix,
                ConstRefStepStrat::Fixed { dr: 1e-3 },
                boundary(Direction::Outwards),
            );
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }

    #[test]
    pub fn test_multi_chan_log_derivative_airy() {
        let w_matrix = w_matrix();

        for r in R_ENDS {
            let mut storage = WaveStorage::default();
            let propagator = AiryLogDerivative::new(
                &w_matrix,
                LinearRefStepStrat::Fixed { dr: 1e-3 },
                boundary(Direction::Outwards),
            );
            let sol = propagate_recorded(propagator, &mut storage, r);

            assert_log_deriv(&sol, &storage);
        }
    }
}
