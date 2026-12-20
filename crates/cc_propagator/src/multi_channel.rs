pub mod airy;
pub mod diabatic_log_derivative;
pub mod numerov;
pub mod quasiadiabatic_log_derivative;

use cc_matrix_utils::faer::copy_lower_to_upper;
use faer::diag::DiagRef;
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{
    self,
    BlockStructure,
};
use faer::linalg::solvers::DenseSolveCore;
use faer::{
    Accum,
    Col,
    ColRef,
    Mat,
    MatMut,
    MatRef,
    Par,
    Shape,
    make_guard,
    unzip,
    zip,
};

use crate::{
    Boundary,
    BoundaryCondition,
    Direction,
    LogDeriv,
    Propagator,
    WaveStorage,
    WithConnectionWatcher,
    WithNodeCount,
    single_channel,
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

/// A multi-channel log-derivative method with its step strategy, which creates propagators.
pub trait LogDerivMethod {
    /// Returns a propagator through `w` that starts from `boundary`.
    fn propagator<'a, W: WMatrix<f64>>(
        &self,
        boundary: Boundary<Matrix>,
        w: &'a W,
    ) -> Box<dyn LogDerivativePropagator<'a> + 'a>;
}

/// Trait for representing W matrix
/// in an equation y''(x) + W(x) y(x) = 0
pub trait WMatrix<E> {
    fn size(&self) -> usize;
    fn value_inplace(&self, r: f64, value: &mut Mat<E>);
}

impl BoundaryCondition {
    /// Returns the multi-channel boundary at `r` for a propagation in `direction` through `w`.
    ///
    /// [`BoundaryCondition::VanishingWkb`] is built in the eigenbasis `W(r) = U diag(w_i) U^T`: the
    /// value is the unit matrix and the derivative `U diag(±sqrt(max(-w_i, 0))) U^T`.
    ///
    /// # Panics
    ///
    /// Panics if the eigendecomposition of `W(r)` fails (for [`BoundaryCondition::VanishingWkb`]).
    pub fn multi_channel_boundary(&self, r: f64, direction: Direction, w: &impl WMatrix<f64>) -> Boundary<Matrix> {
        let size = w.size();
        let (value, derivative) = match *self {
            BoundaryCondition::VanishingWkb => {
                let mut w_value = Matrix::zeros(size, size);
                w.value_inplace(r, &mut w_value);
                let eigen = w_value
                    .self_adjoint_eigen(faer::Side::Lower)
                    .expect("could not diagonalise W at the start radius");

                let sign = match direction {
                    Direction::Outwards => 1.,
                    Direction::Inwards => -1.,
                };
                let kappa = Col::from_fn(size, |i| sign * (-eigen.S()[i]).max(0.).sqrt());

                (
                    Matrix::identity(size, size),
                    eigen.U() * kappa.as_diagonal() * eigen.U().transpose(),
                )
            }
            BoundaryCondition::Set { value, derivative } => (
                Matrix::identity(size, size) * faer::Scale(value),
                Matrix::identity(size, size) * faer::Scale(derivative),
            ),
        };

        Boundary {
            r_start: r,
            direction,
            value,
            derivative,
        }
    }
}

/// Returns the local wavelength of the fastest oscillating solution, estimated from the largest
/// eigenvalue of the symmetric matrix `w`.
///
/// The eigenvalue is estimated in `O(n^2)` as the largest `W_ii + sum_j s_ij`, where
/// `s_ij = sqrt(d^2 + W_ij^2) - |d|` with `d = (W_ii - W_jj) / 2` is the shift of the upper level
/// of the two channels due to their coupling. The shift is `|W_ij|` for a coupling much larger
/// than `|d|`, which gives the Gershgorin bound, and `W_ij^2 / |2 d|` for a much smaller one,
/// where the bound would be far too large. The estimate is exact for two channels and for a
/// diagonal `w`. It is never above the Gershgorin bound, but it can be below the eigenvalue for
/// many channels coupled to each other with the same sign.
///
/// The wavelength is never longer than that of the largest diagonal element. With a negative
/// diagonal the shifts can cancel it, which would give an infinite wavelength although `w` is not
/// small; the magnitude of the diagonal limits the wavelength in this case.
///
/// # Panics
///
/// Panics if `w` is empty or the estimate is NaN.
fn local_wavelength(w: &Mat<f64>) -> f64 {
    let diagonal = w.diagonal().column_vector();
    let shifted = (0..w.ncols()).map(|i| {
        let shift: f64 = w
            .col(i)
            .iter()
            .zip(diagonal.iter())
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, (coupling, w_jj))| {
                let d = (diagonal[i] - w_jj) / 2.;
                (d * d + coupling * coupling).sqrt() - d.abs()
            })
            .sum();

        diagonal[i] + shift
    });

    let largest_diagonal = largest(diagonal.iter().copied());
    single_channel::local_wavelength(largest(shifted).max(largest_diagonal.abs()))
}

/// Returns the largest of the diagonal elements or eigenvalues of `W`.
///
/// # Panics
///
/// Panics if there are no `values` or any of them is NaN.
fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values
        .inspect(|value| assert!(!value.is_nan(), "NaN in the W matrix"))
        .reduce(f64::max)
        .expect("the W matrix is empty")
}

/// Calculates `out = alpha lhs rhs` for a product that is symmetric, e.g. of two functions of one
/// symmetric matrix.
///
/// Only the lower triangle is calculated and mirrored, so `out` is exactly symmetric: an
/// antisymmetric rounding error left in the log-derivative can grow from step to step until it
/// dominates the solution.
pub(crate) fn symmetric_matmul(mut out: MatMut<f64>, lhs: MatRef<f64>, rhs: MatRef<f64>, alpha: f64) {
    triangular::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        lhs,
        BlockStructure::Rectangular,
        rhs,
        BlockStructure::Rectangular,
        alpha,
        Par::Seq,
    );
    copy_lower_to_upper(out);
}

/// Calculates `out = transf^T local transf`, the log-derivative `local` in the adiabatic basis with
/// the rows of `transf` as basis vectors transformed back to the diabatic basis, with `buffer` as
/// scratch.
pub(crate) fn to_diabatic_basis(out: MatMut<f64>, transf: MatRef<f64>, local: MatRef<f64>, mut buffer: MatMut<f64>) {
    matmul(buffer.as_mut(), Accum::Replace, transf.transpose(), local, 1.0, Par::Seq);
    matmul(out, Accum::Replace, buffer.as_ref(), transf, 1.0, Par::Seq);
}

/// Calculates `out = 1 + scale mat`, with the identity matrix `1`.
pub(crate) fn identity_plus_scaled(mut out: MatMut<f64>, scale: f64, mat: MatRef<f64>) {
    zip!(out.as_mut(), mat).for_each(|unzip!(o, m)| *o = scale * m);
    zip!(out.diagonal_mut()).for_each(|unzip!(o)| *o += 1.);
}

pub(crate) fn diag_mat_mul_inplace<N: Shape, K: Shape>(a: DiagRef<f64, N>, b: MatMut<f64, N, K>) {
    let a_shape = a.dim();
    let (b_rows, b_cols) = b.shape();
    assert_eq!(a_shape, b_rows);

    make_guard!(n);
    make_guard!(k);
    let n = b_rows.bind(n);
    let k = b_cols.bind(k);

    let a = a.as_shape(n);
    let mut b = b.as_shape_mut(n, k);

    for j in k.indices() {
        for i in n.indices() {
            b[(i, j)] *= a[i]
        }
    }
}

pub(crate) fn mat_diag_mul_inplace<N: Shape, K: Shape>(a: MatMut<f64, N, K>, b: DiagRef<f64, K>) {
    let (a_rows, a_cols) = a.shape();
    let b_shape = b.dim();
    assert_eq!(a_cols, b_shape);

    make_guard!(n);
    make_guard!(k);
    let n = a_rows.bind(n);
    let k = a_cols.bind(k);

    let mut a = a.as_shape_mut(n, k);
    let b = b.as_shape(k);

    for j in k.indices() {
        for i in n.indices() {
            a[(i, j)] *= b[j]
        }
    }
}

pub(crate) fn mat_diag_add_inplace(a: MatMut<f64>, b: DiagRef<f64>) {
    a.diagonal_mut()
        .column_vector_mut()
        .iter_mut()
        .zip(b.column_vector().iter())
        .for_each(|(b2, y)| *b2 += y);
}

pub(crate) fn mat_diag_sub_inplace(a: MatMut<f64>, b: DiagRef<f64>) {
    a.diagonal_mut()
        .column_vector_mut()
        .iter_mut()
        .zip(b.column_vector().iter())
        .for_each(|(b2, y)| *b2 -= y);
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
        const_ref_grid,
        direction,
        linear_ref_grid,
        max_error,
        print_accuracy_header,
        print_accuracy_row,
        rotate_diag,
        rotation,
        start_sweep,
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

    #[derive(Clone, Debug)]
    enum Method {
        Numerov(ConstRefStepStrat),
        Johnson(ConstRefStepStrat),
        Manolopoulos(ConstRefStepStrat),
        QuasiAdiabatic(ConstRefStepStrat),
        Airy(LinearRefStepStrat),
    }

    // A few hundred steps per propagation, which give errors ~1e-6 for the constant-reference
    // methods.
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
            tolerance: 1e-8,
            dr_min: 1e-3,
            dr_max: 0.5,
            damp_towards_origin: false,
        }
    }

    /// Propagates the exact solution from `r_start` to `r_end`, recording the connections in
    /// `storage`. Returns the error of the end solution (see [`log_deriv_error`] and
    /// [`numerov_error`]) and the node count, which Numerov does not keep.
    fn propagate(
        method: &Method,
        channels: &Rotated,
        r_start: f64,
        r_end: f64,
        storage: &mut WaveStorage<Matrix>,
    ) -> (f64, Option<Nodes>) {
        let boundary = channels.boundary(r_start, r_end);

        match method {
            Method::Numerov(step) => {
                let mut numerov = RatioNumerov::new(channels, step.clone(), boundary);
                numerov.insert_watcher(storage);

                (numerov_error(channels, numerov.propagate_to(r_end)), None)
            }
            Method::Johnson(step) => {
                let propagator = JohnsonLogDerivative::new(channels, step.clone(), boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::Manolopoulos(step) => {
                let propagator = ManolopoulosLogDerivative::new(channels, step.clone(), boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::QuasiAdiabatic(step) => {
                let propagator = QuasiAdiabaticLogDerivative::new(channels, step.clone(), boundary);
                propagate_log_deriv(channels, propagator, storage, r_end)
            }
            Method::Airy(step) => {
                let propagator = AiryLogDerivative::new(channels, step.clone(), boundary);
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

        let errors = [
            (value[(0, 0)] - expected[0]) / scales[0],
            (value[(1, 1)] - expected[1]) / scales[1],
            value[(0, 1)] / off_diagonal_scale,
            value[(1, 0)] / off_diagonal_scale,
        ];

        max_error(errors.map(f64::abs))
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
        let mut error = 0.;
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

                    error = max_error([
                        error,
                        (value[i] - (channel.wave)(r).0).abs() / amplitude,
                        value[1 - i].abs() / amplitude,
                    ]);
                }
            }
        }

        error
    }

    /// Propagates the exact solution of `channels` from `r_start` to `r_end`. Returns the errors of
    /// the end solution and of the reconstructed wavefunction, and the node count.
    fn propagation_errors(method: &Method, channels: &Rotated, r_start: f64, r_end: f64) -> ((f64, f64), Option<Nodes>) {
        let mut storage = WaveStorage::default();
        let (error, nodes) = propagate(method, channels, r_start, r_end, &mut storage);
        let closed = channels.0.each_ref().map(|c| (c.w)(r_start) < 0. && (c.w)(r_end) < 0.);

        ((error, reconstruction_error(&storage, channels, closed)), nodes)
    }

    /// Channels propagated from the first to the second radius of `range`. The direction is fixed,
    /// since a closed channel has to grow in it.
    struct Case {
        label: String,
        channels: Rotated,
        range: (f64, f64),
    }

    /// `W_1 = -(r - 7)` and `W_2 = -2 (r - 7.5)` (Airy functions); both channels cross their
    /// turning points, at different `r`.
    fn linear() -> Vec<Case> {
        [(1., 8.5), (8.5, 1.)]
            .into_iter()
            .map(|range| Case {
                label: "linear".to_string(),
                channels: Rotated([AnalyticChannel::linear(1., 7.), AnalyticChannel::linear(2., 7.5)]),
                range,
            })
            .collect()
    }

    /// Free waves with different `k`, `l` and phases, and free waves with a closed channel, which
    /// grows from 1 at the start in the direction of propagation.
    fn free_waves() -> Vec<Case> {
        let mut cases = vec![];
        for (range, sign) in [((2., 40.), 1.), ((40., 2.), -1.)] {
            let pairs = [
                (
                    "open",
                    [AnalyticChannel::free(1.3, 0, 0.6), AnalyticChannel::free(0.7, 2, 2.)],
                ),
                (
                    "closed pair 0",
                    [AnalyticChannel::free(1.3, 1, 0.), AnalyticChannel::closed(2. * sign, range.0)],
                ),
                (
                    "closed pair 1",
                    [
                        AnalyticChannel::free(0.9, 3, PI / 2.),
                        AnalyticChannel::closed(0.5 * sign, range.0),
                    ],
                ),
            ];

            cases.extend(pairs.map(|(label, pair)| Case {
                label: label.to_string(),
                channels: Rotated(pair),
                range,
            }));
        }

        cases
    }

    /// Zero-energy s-waves in `1/r^4` and `1/r^6` with a common hard wall at `r0 = 0.25`; the
    /// reconstruction covers the whole range from the wall region to the long range.
    fn power_laws() -> Vec<Case> {
        [(0.275, 30.), (30., 0.275)]
            .into_iter()
            .map(|range| Case {
                label: "power laws".to_string(),
                channels: Rotated([AnalyticChannel::power_law(4, 0.25), AnalyticChannel::power_law(6, 0.25)]),
                range,
            })
            .collect()
    }

    /// Compares the end solution, the reconstructed wavefunction and the node count of each case
    /// with the exact ones.
    fn check(method: &Method, cases: Vec<Case>, (tolerance, wave_tolerance): (f64, f64)) {
        for Case { label, channels, range } in &cases {
            let (r_start, r_end) = *range;
            let label = format!("{method:?}, {label}, {r_start} -> {r_end}");
            let ((error, wave_error), nodes) = propagation_errors(method, channels, r_start, r_end);

            assert_approx_eq!(error, 0., tolerance, "{label}");
            assert_approx_eq!(wave_error, 0., wave_tolerance, "{label}");
            if let Some(nodes) = nodes {
                assert_eq!(nodes, channels.zeros(r_start, r_end), "{label}");
            }
        }
    }

    /// Matrices with a known largest eigenvalue: two coupled channels, where the estimate is exact,
    /// a uniform coupling `c` of `n` degenerate channels, with the eigenvalue `W_ii + (n - 1) c`,
    /// and channels coupled weakly to the first one, in second-order perturbation theory. With a
    /// negative diagonal, the coupling must not lengthen the wavelength of its largest element,
    /// whether the largest eigenvalue is zero or positive.
    ///
    /// Regression: the coupling was ignored, which gave an infinite wavelength for a zero diagonal.
    #[test]
    fn test_local_wavelength() {
        let uniform = |diagonal: f64, c: f64| Matrix::from_fn(5, 5, |i, j| if i == j { diagonal } else { c });
        let weak = Matrix::from_fn(4, 4, |i, j| match (i, j) {
            _ if i == j => 50. - 100. * i as f64,
            (0, _) | (_, 0) => -0.1,
            _ => 0.,
        });

        for (label, w, largest) in [
            ("one channel", mat![[7.]], 7.),
            ("diagonal", mat![[-200., 0.], [0., 3.]], 3.),
            ("zero diagonal", mat![[0., -4.], [-4., 0.]], 4.),
            ("rotated", rotate_diag(25., 81.), 81.),
            ("rotated, closed", rotate_diag(90., -50.), 90.),
            ("uniform", uniform(2., 3.), 14.),
            ("weak", weak, 50. + 0.01 * (1. / 100. + 1. / 200. + 1. / 300.)),
            ("negative diagonal, zero eigenvalue", mat![[-5., 5.], [5., -5.]], 5.),
            ("negative diagonal, open", rotate_diag(9., -500.), 245.5),
        ] {
            assert_approx_eq!(local_wavelength(&w), 2. * PI / f64::sqrt(largest), 1e-10, "{label}");
        }
    }

    #[test]
    #[should_panic(expected = "NaN in the W matrix")]
    fn test_local_wavelength_nan() {
        local_wavelength(&mat![[1., f64::NAN], [f64::NAN, 2.]]);
    }

    // The tolerances are (end solution, reconstructed wavefunction).

    #[test]
    fn test_analytic_numerov() {
        let method = Method::Numerov(const_ref_step());

        check(&method, linear(), (2e-6, 2e-5));
        check(&method, free_waves(), (1e-5, 5e-5));
        check(&method, power_laws(), (2e-6, 2e-5));
    }

    #[test]
    fn test_analytic_johnson() {
        let method = Method::Johnson(const_ref_step());

        check(&method, linear(), (1e-5, 5e-6));
        check(&method, free_waves(), (3e-5, 3e-5));
        check(&method, power_laws(), (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_manolopoulos() {
        let method = Method::Manolopoulos(const_ref_step());

        check(&method, linear(), (2e-5, 1e-5));
        check(&method, free_waves(), (3e-5, 3e-5));
        check(&method, power_laws(), (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_quasi_adiabatic() {
        let method = Method::QuasiAdiabatic(const_ref_step());

        check(&method, linear(), (5e-6, 5e-6));
        // the last pair has an exact crossing of the eigenvalues of `W` at r = 3.4, where the
        // eigenvectors are ill-conditioned (3e-5; 1e-8 with 10 times smaller steps)
        check(&method, free_waves(), (1e-4, 1e-4));
        check(&method, power_laws(), (1e-5, 1e-5));
    }

    #[test]
    fn test_analytic_airy() {
        let method = Method::Airy(linear_ref_step());

        check(&method, linear(), (2e-12, 2e-12));
        check(&method, free_waves(), (1e-8, 1e-8));
        check(&method, power_laws(), (3e-9, 2e-8));
    }

    /// As the single-channel `accuracy_table`, for the coupled propagators.
    #[test]
    #[ignore = "prints a table; run in release mode with `accuracy_table -- --ignored --nocapture --test-threads=1`"]
    fn accuracy_table() {
        let const_ref_methods: [fn(ConstRefStepStrat) -> Method; 4] =
            [Method::Numerov, Method::Johnson, Method::Manolopoulos, Method::QuasiAdiabatic];
        let methods: Vec<Method> = const_ref_methods
            .into_iter()
            .flat_map(|method| const_ref_grid().into_iter().map(method))
            .chain(linear_ref_grid(0.5).into_iter().map(Method::Airy))
            .collect();

        for (title, cases) in [
            ("linear", linear()),
            ("free waves", free_waves()),
            ("power laws", power_laws()),
        ] {
            print_accuracy_header(&format!("multi channel, {title}"));

            for method in &methods {
                let mut errors = vec![];
                for case in &cases {
                    let (r_start, r_end) = case.range;
                    errors.extend(
                        start_sweep(r_start).map(|r_start| propagation_errors(method, &case.channels, r_start, r_end).0),
                    );
                }
                print_accuracy_row(&format!("{method:?}"), errors);
            }
        }
    }

    /// The Numerov step doubles from `dr_min` until doubling would exceed
    /// `wavelength / wave_ratio`, with the wavelength of the largest eigenvalue of `W`, here
    /// `9² = 81`: `1e-8 * 2^16 = 6.5536e-4`. The factors `f = 1 + dr^2 W / 12` of the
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

        let methods = [
            Method::Johnson(const_ref_step()),
            Method::Manolopoulos(const_ref_step()),
            Method::QuasiAdiabatic(const_ref_step()),
            Method::Airy(linear_ref_step()),
        ];

        for method in methods {
            for r_end in (1..=40).map(|i| 1e-3 * i as f64) {
                let mut storage = WaveStorage::default();
                let (error, nodes) = propagate(&method, &channels, 2., r_end, &mut storage);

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
            dr_min: 1e-3,
            dr_max: 1.,
            damp_towards_origin: false,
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

    /// Many open and closed channels with a coupling that varies with `r`, so that the local basis
    /// rotates. The log-derivative must stay symmetric and the methods must agree with Johnson's at
    /// a smaller step; rounding errors that grow from step to step show up in both.
    #[test]
    fn test_many_channels() {
        struct ManyChannels;

        impl WMatrix<f64> for ManyChannels {
            fn size(&self) -> usize {
                30
            }

            fn value_inplace(&self, r: f64, value: &mut Matrix) {
                value.copy_from(Matrix::from_fn(30, 30, |i, j| {
                    if i == j {
                        20. - i as f64 - 2. / r
                    } else {
                        (-r / 5.).exp() / (1. + i.abs_diff(j) as f64)
                    }
                }));
            }
        }

        let boundary = || Boundary {
            r_start: 1.,
            direction: Direction::Outwards,
            value: Matrix::identity(30, 30),
            derivative: Matrix::identity(30, 30),
        };
        let const_step = |dr| ConstRefStepStrat::Fixed { dr };
        let johnson = |dr| {
            JohnsonLogDerivative::new(&ManyChannels, const_step(dr), boundary())
                .propagate_to(11.)
                .sol
                .0
                .clone()
        };
        let manolopoulos = |dr| {
            ManolopoulosLogDerivative::new(&ManyChannels, const_step(dr), boundary())
                .propagate_to(11.)
                .sol
                .0
                .clone()
        };
        let quasi_adiabatic = |dr| {
            QuasiAdiabaticLogDerivative::new(&ManyChannels, const_step(dr), boundary())
                .propagate_to(11.)
                .sol
                .0
                .clone()
        };
        let airy = |dr| {
            AiryLogDerivative::new(&ManyChannels, LinearRefStepStrat::Fixed { dr }, boundary())
                .propagate_to(11.)
                .sol
                .0
                .clone()
        };

        let reference = johnson(2.5e-3);
        let scale = reference.norm_max();
        // Airy neglects the off-diagonal derivative of `W` in the local basis, an error ~`dr²`
        for (method, value, tolerance) in [
            ("Johnson", johnson(5e-3), 5e-8),
            ("Manolopoulos", manolopoulos(5e-3), 5e-9),
            ("QuasiAdiabatic", quasi_adiabatic(5e-3), 5e-9),
            ("Airy", airy(5e-3), 2e-7),
        ] {
            assert_approx_eq!((&value - value.transpose()).norm_max() / scale, 0., 1e-14, "{method}");
            assert_approx_eq!((&value - &reference).norm_max() / scale, 0., tolerance, "{method}");
        }
    }

    /// `W = 0`, for which the propagators are exact at any step size, and `W` linear in `r` for
    /// Airy, in short steps: only the rounding error is left, and it must not grow as `1 / dr`.
    /// For the power laws with a small `dr_min` it must stay below the error of the method.
    ///
    /// Regression: the imbeddings `~1 / dr` cancelled in each step, which lost `~ε / dr`, and were
    /// NaN at `W = 0` for Manolopoulos and the quasi-adiabatic method.
    #[test]
    fn test_short_steps() {
        // psi = r - r_0, with r_0 not at the end of a step, where the log-derivative is infinite
        let zero_energy = |r_0: f64| AnalyticChannel {
            w: Box::new(|_| 0.),
            wave: Box::new(move |r| (r - r_0, 1.)),
        };
        let zero_w = || {
            [(1., 8.5), (8.5, 1.)].map(|range| Case {
                label: "W = 0".to_string(),
                channels: Rotated([zero_energy(3.3034), zero_energy(5.1047)]),
                range,
            })
        };

        let const_ref_methods: [fn(ConstRefStepStrat) -> Method; 3] =
            [Method::Johnson, Method::Manolopoulos, Method::QuasiAdiabatic];

        for dr in [1e-2, 1e-3] {
            let step = ConstRefStepStrat::Fixed { dr };
            let airy = Method::Airy(LinearRefStepStrat::Fixed { dr });

            // the reconstruction error is relative to the WKB amplitude, infinite for `W = 0`
            let tolerances = (1e-11, 1e-11);
            for method in const_ref_methods {
                check(&method(step.clone()), zero_w().into(), tolerances);
            }
            check(&airy, zero_w().into(), tolerances);
            check(&airy, linear(), tolerances);
        }

        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-5,
            dr_max: 0.01,
            wave_ratio: 1000.,
        };
        for method in const_ref_methods {
            check(&method(step.clone()), power_laws(), (1e-9, 1e-9));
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

        let continued: [(&str, Box<dyn LogDerivativePropagator>); 4] = [
            (
                "Johnson",
                Box::new(JohnsonLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                "Manolopoulos",
                Box::new(ManolopoulosLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                "QuasiAdiabatic",
                Box::new(QuasiAdiabaticLogDerivative::from_log_derivative(
                    &channels,
                    const_ref_step(),
                    solution.clone(),
                    nodes,
                )),
            ),
            (
                "Airy",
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
            assert_approx_eq!(error, 0., 1e-5, "{method}");
            assert_eq!(propagator.nodes(), channels.zeros(r_start, r_end), "{method}");
        }
    }

    /// `W = U diag(-4, 9) U^T` has one closed channel (`kappa = 2`) and one open channel, whose
    /// WKB derivative is zero.
    #[test]
    fn test_multi_channel_boundary() {
        struct ConstW(Matrix);

        impl WMatrix<f64> for ConstW {
            fn size(&self) -> usize {
                self.0.nrows()
            }

            fn value_inplace(&self, _r: f64, value: &mut Matrix) {
                value.copy_from(&self.0);
            }
        }

        let w = ConstW(rotate_diag(-4., 9.));
        let identity = Matrix::identity(2, 2);
        let vanishing = BoundaryCondition::VanishingWkb;
        let set = BoundaryCondition::Set {
            value: 2.,
            derivative: 3.,
        };
        let cases = [
            (vanishing, Direction::Outwards, identity.clone(), rotate_diag(2., 0.)),
            (vanishing, Direction::Inwards, identity.clone(), rotate_diag(-2., 0.)),
            (set, Direction::Outwards, &identity * 2., &identity * 3.),
        ];

        for (condition, direction, value, derivative) in cases {
            let boundary = condition.multi_channel_boundary(1.5, direction, &w);
            let case = format!("{condition:?}, {direction:?}");
            assert_eq!(boundary.r_start, 1.5, "{case}");
            assert_approx_eq!(mat => boundary.value, value, 1e-14, "{case}");
            assert_approx_eq!(mat => boundary.derivative, derivative, 1e-14, "{case}");
        }
    }
}
