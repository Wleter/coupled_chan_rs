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

/// Comparisons with analytic solutions of `Psi'' = -W Psi` for two channels coupled by a constant
/// rotation: `W = U diag(w_1, w_2) U^T` has the solution `Psi = U diag(psi_1, psi_2) U^T`, so in
/// the basis of `U` the propagated solution is diagonal with the single-channel values.
#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cc_math_utils::assert_approx_eq;
    use faer::{
        Col,
        mat,
    };

    use super::*;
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
    use crate::test_utils::{
        AnalyticChannel,
        direction,
        rotate_diag,
        rotation,
    };
    use crate::{
        Boundary,
        Direction,
        Nodes,
        Ratio,
        Solution,
    };

    struct Rotated([AnalyticChannel; 2]);

    impl Rotated {
        /// Returns `U diag(f(channel 1), f(channel 2)) U^T`.
        fn rotated(&self, f: impl Fn(&AnalyticChannel) -> f64) -> Matrix {
            rotate_diag(f(&self.0[0]), f(&self.0[1]))
        }

        /// Returns the exact solution at `r_start` for a propagation to `r_end`.
        fn boundary(&self, r_start: f64, r_end: f64) -> Boundary<Matrix> {
            Boundary {
                r_start,
                direction: direction(r_start, r_end),
                value: self.rotated(|c| (c.wave)(r_start).0),
                derivative: self.rotated(|c| (c.wave)(r_start).1),
            }
        }

        /// Returns the number of zeros of `det Psi = psi_1 psi_2` between `r_a` and `r_b`.
        fn zeros(&self, r_a: f64, r_b: f64) -> Nodes {
            Nodes(self.0.iter().map(|c| c.zeros(r_a, r_b)).sum())
        }
    }

    impl WMatrix<f64> for Rotated {
        fn size(&self) -> usize {
            2
        }

        fn value_inplace(&self, r: f64, value: &mut Matrix) {
            value.copy_from(self.rotated(|c| (c.w)(r)));
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Method {
        Numerov,
        Johnson,
        Manolopoulos,
        QuasiAdiabatic,
        Airy,
    }

    // Each step loses ~`ε / (dr |psi' / psi|)` to rounding, so `dr_min` is not smaller than
    // needed (see the single-channel tests); a few hundred steps per propagation give errors ~1e-6
    // for the constant-reference methods.
    fn const_ref_step() -> ConstRefStepStrat {
        ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-3,
            dr_max: 0.1,
            wave_ratio: 100.,
        }
    }

    // as in the single-channel tests, except for `dr_max`: steps of up to 1 give an error of 2e-8
    // for the free waves with a closed channel
    fn linear_ref_step() -> LinearRefStepStrat {
        LinearRefStepStrat::ErrorEstimated {
            tolerance: 1e-7,
            change_power: 3.,
            dr_min: 1e-3,
            dr_max: 0.5,
        }
    }

    /// Propagates the exact solution from `r_start` to `r_end`, recording the connections in
    /// `storage`. Returns the error of the end solution (see [`log_deriv_error`] and
    /// [`numerov_error`]) and the node count, which Numerov does not keep.
    fn propagate(
        method: Method,
        channels: &Rotated,
        r_start: f64,
        r_end: f64,
        storage: &mut WaveStorage<Matrix>,
    ) -> (f64, Option<Nodes>) {
        let boundary = channels.boundary(r_start, r_end);
        let step = const_ref_step();

        match method {
            Method::Numerov => {
                let mut numerov = RatioNumerov::new(channels, step, boundary);
                numerov.insert_watcher(storage);

                (numerov_error(channels, numerov.propagate_to(r_end)), None)
            }
            Method::Johnson => {
                let propagator = JohnsonLogDerivative::new(channels, step, boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::Manolopoulos => {
                let propagator = ManolopoulosLogDerivative::new(channels, step, boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::QuasiAdiabatic => {
                let propagator = QuasiAdiabaticLogDerivative::new(channels, step, boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::Airy => {
                let propagator = AiryLogDerivative::new(channels, linear_ref_step(), boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
        }
    }

    fn propagate_log_deriv<'a>(
        channels: &Rotated,
        mut propagator: impl LogDerivativePropagator<'a>,
        storage: &'a mut WaveStorage<Matrix>,
        r_end: f64,
    ) -> (f64, Option<Nodes>) {
        propagator.insert_watcher(storage);
        let error = log_deriv_error(channels, propagator.propagate_to(r_end));

        (error, Some(propagator.nodes()))
    }

    /// Returns the largest error of the log-derivative in the basis of `U`, relative to the scales
    /// of [`AnalyticChannel::log_deriv`].
    fn log_deriv_error(channels: &Rotated, sol: &Solution<LogDeriv<Matrix>>) -> f64 {
        let [(expected_1, scale_1), (expected_2, scale_2)] = channels.0.each_ref().map(|c| c.log_deriv(sol.r));

        eigenbasis_error(&sol.sol.0, [expected_1, expected_2], [scale_1, scale_2])
    }

    /// As [`log_deriv_error`] for Numerov, which holds the ratio `F(r) F(r - dr)^-1` of
    /// `F = (1 + dr² W / 12) Psi`, with the scales of [`AnalyticChannel::ratio`].
    fn numerov_error(channels: &Rotated, sol: &Solution<Ratio<Matrix>>) -> f64 {
        let f = |i: usize, r: f64| 1. + sol.dr * sol.dr / 12. * (channels.0[i].w)(r);

        // the `f` factors are diagonal in the basis of `U`
        let u = rotation();
        let mut ratio = u.transpose() * &sol.sol.0 * &u;
        for i in 0..2 {
            for j in 0..2 {
                ratio[(i, j)] *= f(j, sol.r - sol.dr) / f(i, sol.r);
            }
        }
        let ratio = &u * ratio * u.transpose();

        let [(expected_1, scale_1), (expected_2, scale_2)] = channels.0.each_ref().map(|c| c.ratio(sol.r, sol.dr));

        eigenbasis_error(&ratio, [expected_1, expected_2], [scale_1, scale_2])
    }

    /// Returns the largest error of `value`, transformed to the basis of `U`, against
    /// `diag(expected)`, with the diagonal relative to `scales` and the off-diagonal relative to
    /// the larger scale.
    fn eigenbasis_error(value: &Matrix, expected: [f64; 2], scales: [f64; 2]) -> f64 {
        let u = rotation();
        let value = u.transpose() * value * &u;
        let off_diagonal_scale = scales[0].max(scales[1]);

        [
            (value[(0, 0)] - expected[0]) / scales[0],
            (value[(1, 1)] - expected[1]) / scales[1],
            value[(0, 1)] / off_diagonal_scale,
            value[(1, 0)] / off_diagonal_scale,
        ]
        .into_iter()
        .fold(0., |max, error| f64::max(max, error.abs()))
    }

    /// Returns the largest error of the eigenchannel solutions `U e_i psi_i` reconstructed from
    /// `storage`, in the basis of `U` and relative to [`AnalyticChannel::amplitude`], starting
    /// from the exact value at either end.
    ///
    /// A solution is stable to reconstruct only in the direction in which it is not outgrown by
    /// another one. With a channel that is closed throughout, which grows in the direction of
    /// propagation, only the other channel is reconstructed, from the end of the propagation.
    fn reconstruction_error(storage: &WaveStorage<Matrix>, channels: &Rotated, closed: [bool; 2]) -> f64 {
        let u = rotation();
        let mut error: f64 = 0.;
        let directions: &[bool] = if closed.contains(&true) { &[true] } else { &[true, false] };

        for (i, channel) in channels.0.iter().enumerate().filter(|&(i, _)| !closed[i]) {
            for &last_first in directions {
                let r_init = if last_first {
                    *storage.rs.last().unwrap()
                } else {
                    storage.rs[0]
                };
                let mut wave_init = Col::zeros(2);
                wave_init[i] = (channel.wave)(r_init).0;
                let (rs, values) = storage.reconstruct((&u * wave_init).as_ref(), last_first);

                for (r, value) in rs.into_iter().zip(values) {
                    let value = u.transpose() * Col::from_fn(2, |j| value[j]);
                    let amplitude = channel.amplitude(r);

                    error = error
                        .max((value[i] - (channel.wave)(r).0).abs() / amplitude)
                        .max(value[1 - i].abs() / amplitude);
                }
            }
        }

        error
    }

    /// Propagates the exact solution of `channels` from `r_start` to `r_end` and compares the end
    /// solution, the reconstructed wavefunction and the node count with the exact ones.
    fn check(
        method: Method,
        channels: &Rotated,
        (r_start, r_end): (f64, f64),
        (tolerance, wave_tolerance): (f64, f64),
        label: &str,
    ) {
        let label = format!("{method:?}, {label}, {r_start} -> {r_end}");
        let mut storage = WaveStorage::default();
        let (error, nodes) = propagate(method, channels, r_start, r_end, &mut storage);

        let closed = channels.0.each_ref().map(|c| (c.w)(r_start) < 0. && (c.w)(r_end) < 0.);
        assert_approx_eq!(error, 0., tolerance, "{label}");
        assert_approx_eq!(
            reconstruction_error(&storage, channels, closed),
            0.,
            wave_tolerance,
            "{label}"
        );
        if let Some(nodes) = nodes {
            assert_eq!(nodes, channels.zeros(r_start, r_end), "{label}");
        }
    }

    /// `W_1 = -(r - 7)` and `W_2 = -2 (r - 7.5)` (Airy functions); both channels cross their
    /// turning points, at different `r`.
    fn check_linear(method: Method, tolerances: (f64, f64)) {
        let channels = Rotated([AnalyticChannel::linear(1., 7.), AnalyticChannel::linear(2., 7.5)]);

        for range in [(1., 8.5), (8.5, 1.)] {
            check(method, &channels, range, tolerances, "linear");
        }
    }

    /// Free waves with different `k`, `l` and phases, and free waves with a closed channel, which
    /// grows from 1 at the start in the direction of propagation.
    fn check_free_waves(method: Method, tolerances: (f64, f64)) {
        let open = || [AnalyticChannel::free(1.3, 0, 0.6), AnalyticChannel::free(0.7, 2, 2.)];
        let with_closed = |sign: f64, r_start: f64| {
            [
                [AnalyticChannel::free(1.3, 1, 0.), AnalyticChannel::closed(2. * sign, r_start)],
                [
                    AnalyticChannel::free(0.9, 3, PI / 2.),
                    AnalyticChannel::closed(0.5 * sign, r_start),
                ],
            ]
        };

        for ((r_start, r_end), sign) in [((2., 40.), 1.), ((40., 2.), -1.)] {
            check(method, &Rotated(open()), (r_start, r_end), tolerances, "open");

            for (i, pair) in with_closed(sign, r_start).into_iter().enumerate() {
                check(
                    method,
                    &Rotated(pair),
                    (r_start, r_end),
                    tolerances,
                    &format!("closed pair {i}"),
                );
            }
        }
    }

    /// Zero-energy s-waves in `1/r^4` and `1/r^6` with a common hard wall at `r0 = 0.25`; the
    /// reconstruction covers the whole range from the wall region to the long range.
    fn check_power_laws(method: Method, tolerances: (f64, f64)) {
        let channels = Rotated([AnalyticChannel::power_law(4, 0.25), AnalyticChannel::power_law(6, 0.25)]);

        for range in [(0.275, 30.), (30., 0.275)] {
            check(method, &channels, range, tolerances, "power laws");
        }
    }

    // The tolerances are (end solution, reconstructed wavefunction).

    #[test]
    fn test_analytic_numerov() {
        check_linear(Method::Numerov, (2e-6, 2e-5));
        check_free_waves(Method::Numerov, (1e-5, 5e-5));
        check_power_laws(Method::Numerov, (2e-6, 2e-5));
    }

    #[test]
    fn test_analytic_johnson() {
        check_linear(Method::Johnson, (1e-5, 5e-6));
        check_free_waves(Method::Johnson, (3e-5, 3e-5));
        check_power_laws(Method::Johnson, (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_manolopoulos() {
        check_linear(Method::Manolopoulos, (2e-5, 1e-5));
        check_free_waves(Method::Manolopoulos, (3e-5, 3e-5));
        check_power_laws(Method::Manolopoulos, (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_quasi_adiabatic() {
        check_linear(Method::QuasiAdiabatic, (5e-6, 5e-6));
        // the last pair has an exact crossing of the eigenvalues of `W` at r = 3.4, where the
        // eigenvectors are ill-conditioned (3e-5; 1e-8 with 10 times smaller steps)
        check_free_waves(Method::QuasiAdiabatic, (1e-4, 1e-4));
        check_power_laws(Method::QuasiAdiabatic, (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_airy() {
        check_linear(Method::Airy, (5e-12, 5e-12));
        check_free_waves(Method::Airy, (1e-8, 1e-8));
        check_power_laws(Method::Airy, (5e-8, 5e-8));
    }

    /// The Numerov step doubles from `dr_min` until doubling would exceed
    /// `wavelength / wave_ratio`, with the wavelength of the largest diagonal element of `W`, here
    /// `(5² + 9²) / 2 = 53`: `1e-8 * 2^16 = 6.5536e-4`. The factors `f = 1 + dr^2 W / 12` of the
    /// doubled steps must stay accurate although `dr^2 W / 12` is comparable to the rounding error
    /// of `f` at `dr_min`.
    ///
    /// Regression: doubling rescaled `f` as `4 f - 3 I`, which multiplies its rounding error by 4
    /// per doubling; the ratio error here was 2.1e-6 and the wavefunction error 3.9e-5.
    #[test]
    fn test_numerov_step_doubling() {
        let channels = Rotated([AnalyticChannel::free(5., 0, 0.4), AnalyticChannel::free(9., 0, 1.1)]);
        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-8,
            dr_max: 1e-3,
            wave_ratio: 1000.,
        };
        let mut storage = WaveStorage::default();
        let mut numerov = RatioNumerov::new(&channels, step, channels.boundary(2., 0.));
        numerov.insert_watcher(&mut storage);
        let sol = numerov.propagate_to(2. - PI / 15.);

        assert_approx_eq!(sol.dr, -6.5536e-4, 1e-10);
        assert_approx_eq!(numerov_error(&channels, sol), 0., 1e-8);
        // the steps of `dr_min` lose ~`ε / (dr |Psi' Psi^-1|)` each to rounding
        assert_approx_eq!(reconstruction_error(&storage, &channels, [false; 2]), 0., 1e-7);
    }

    /// Constant `W`, for which the Manolopoulos reference (the diagonal of `W`, exact for
    /// diagonal `W`) and the quasi-adiabatic reference (the eigenvalues of `W`, exact for coupled
    /// `W`) leave only rounding. Fixed steps of 0.1 from `-6` leave `dr + O(1e-15)` before `1.5`,
    /// which must not become a last step of `O(1e-15)`.
    #[test]
    fn test_log_derivative_fixed_steps() {
        struct ConstantW(Matrix);

        impl WMatrix<f64> for ConstantW {
            fn size(&self) -> usize {
                self.0.nrows()
            }

            fn value_inplace(&self, _r: f64, value: &mut Matrix) {
                value.copy_from(&self.0);
            }
        }

        const K: [f64; 2] = [5., 9.];
        let phase = |k: f64, r: f64| k * r + 0.4;

        for coupled in [false, true] {
            let transform = |d1: f64, d2: f64| {
                if coupled {
                    rotate_diag(d1, d2)
                } else {
                    mat![[d1, 0.], [0., d2]]
                }
            };
            let w_matrix = ConstantW(transform(K[0] * K[0], K[1] * K[1]));

            for (direction, r_start, r_end) in [(Direction::Outwards, -6., 1.5), (Direction::Inwards, 1.5, -6.)] {
                let boundary = Boundary {
                    r_start,
                    direction,
                    value: transform(phase(K[0], r_start).cos(), phase(K[1], r_start).cos()),
                    derivative: transform(-K[0] * phase(K[0], r_start).sin(), -K[1] * phase(K[1], r_start).sin()),
                };
                let step = ConstRefStepStrat::Fixed { dr: 0.1 };
                let sol = if coupled {
                    QuasiAdiabaticLogDerivative::new(&w_matrix, step, boundary)
                        .propagate_to(r_end)
                        .clone()
                } else {
                    ManolopoulosLogDerivative::new(&w_matrix, step, boundary)
                        .propagate_to(r_end)
                        .clone()
                };

                let expected = transform(-K[0] * phase(K[0], r_end).tan(), -K[1] * phase(K[1], r_end).tan());
                assert_eq!(sol.r, r_end, "coupled = {coupled}, {direction:?}");
                assert_approx_eq!(mat => sol.sol.0, expected, 1e-10, "coupled = {coupled}, {direction:?}");
            }
        }
    }

    /// As the single-channel `test_propagate_to_small_radius`.
    ///
    /// Regression: the propagation stopped just before `r_end` and took a last step of ~`1e-17`,
    /// which lost all precision.
    #[test]
    fn test_propagate_to_small_radius() {
        let channels = Rotated([AnalyticChannel::free(1.3, 0, 0.6), AnalyticChannel::free(0.7, 0, 2.)]);

        for method in [Method::Johnson, Method::Manolopoulos, Method::QuasiAdiabatic, Method::Airy] {
            for r_end in (1..=40).map(|i| 1e-3 * i as f64) {
                let mut storage = WaveStorage::default();
                let (error, nodes) = propagate(method, &channels, 2., r_end, &mut storage);

                assert_approx_eq!(error, 0., 1e-5, "{method:?}, r_end = {r_end}");
                let shortest = storage.rs.windows(2).map(|r| r[0] - r[1]).fold(f64::INFINITY, f64::min);
                assert_eq!(storage.rs.last(), Some(&r_end), "{method:?}, r_end = {r_end}");
                assert!(shortest > 4e-4, "{method:?}, r_end = {r_end}, shortest step {shortest}");
                assert_eq!(nodes, Some(channels.zeros(2., r_end)), "{method:?}, r_end = {r_end}");
            }
        }
    }

    /// For a linear `W` the estimate of `W''` vanishes, so the error-estimated step grows to
    /// `dr_max`, and the propagator stays exact.
    #[test]
    fn test_airy_error_estimated_linear() {
        let channels = Rotated([AnalyticChannel::linear(1., 0.), AnalyticChannel::linear(2., 0.)]);
        let step = LinearRefStepStrat::ErrorEstimated {
            tolerance: 1e-10,
            change_power: 3.,
            dr_min: 1e-3,
            dr_max: 1.,
        };
        let mut airy = AiryLogDerivative::new(&channels, step, channels.boundary(-6., 1.5));

        // the step at most doubles, so 1e-3 -> 1 takes 10 steps
        for _ in 0..12 {
            airy.step();
        }
        assert_eq!(airy.step().dr, 1.);

        assert_approx_eq!(log_deriv_error(&channels, airy.propagate_to(1.5)), 0., 1e-9);
    }

    /// The Airy propagator is exact for a linear `W` at any step size, so the node count, summed
    /// over the channels, must not depend on it, including steps longer than half a wavelength.
    ///
    /// Regression: each step added at most one node per channel.
    #[test]
    fn test_airy_node_count_long_steps() {
        let channels = Rotated([AnalyticChannel::linear(1., 0.), AnalyticChannel::linear(2., 0.5)]);

        for (r_start, r_end) in [(-6., 1.5), (1.5, -6.)] {
            for dr in [0.5, 1.5, 2.5, 7.5] {
                let step = LinearRefStepStrat::Fixed { dr };
                let mut airy = AiryLogDerivative::new(&channels, step, channels.boundary(r_start, r_end));
                airy.propagate_to(r_end);

                assert_eq!(
                    airy.nodes(),
                    channels.zeros(r_start, r_end),
                    "{r_start} -> {r_end}, dr = {dr}"
                );
            }
        }
    }

    /// Switching the propagator mid-way, as for different short- and long-range methods: the new
    /// propagator continues from the solution and the node count of the first one.
    #[test]
    fn test_from_log_derivative() {
        let channels = Rotated([AnalyticChannel::free(1.3, 0, 0.6), AnalyticChannel::free(0.7, 2, 2.)]);
        let (r_start, r_switch, r_end) = (2., 15., 40.);

        let mut first = ManolopoulosLogDerivative::new(&channels, const_ref_step(), channels.boundary(r_start, r_end));
        let solution = first.propagate_to(r_switch).clone();
        let nodes = first.nodes();

        let continued: [(Method, Box<dyn LogDerivativePropagator>); 4] = [
            (
                Method::Johnson,
                Box::new(JohnsonLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                Method::Manolopoulos,
                Box::new(ManolopoulosLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                Method::QuasiAdiabatic,
                Box::new(QuasiAdiabaticLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                Method::Airy,
                Box::new(AiryLogDerivative::from_log_derivative(
                    &channels,
                    linear_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
        ];

        for (method, mut propagator) in continued {
            let error = log_deriv_error(&channels, propagator.propagate_to(r_end));

            // dominated by the first propagator (2e-6)
            assert_approx_eq!(error, 0., 1e-5, "{method:?}");
            assert_eq!(propagator.nodes(), channels.zeros(r_start, r_end), "{method:?}");
        }
    }
}
