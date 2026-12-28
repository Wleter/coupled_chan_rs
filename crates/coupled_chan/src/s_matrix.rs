use std::f64::consts::PI;

use cc_propagator::multi_channel::{
    Matrix,
    WMatrix,
};
use cc_propagator::{
    LogDeriv,
    Ratio,
    Solution,
};
use faer::linalg::solvers::DenseSolveCore;
use faer::{
    Mat,
    MatRef,
    c64,
};
use num_complex::Complex64;

use crate::asymptotic::{
    AsymptoticChannel,
    AsymptoticChannels,
    FreeSolutions,
};
use crate::coupling::{
    Asymptote,
    CollisionWMatrix,
    RCoupling,
};

/// Probabilities of the outcomes of a collision that starts in one channel, a partial wave of the
/// entrance state.
///
/// They are contributions to cross sections: `σ = g π/k² Σ P` over the channels of the state, with
/// the factor `g` for identical particles. Without a reaction `elastic + inelastic = 2 (1 - Re
/// S_jj)`, so the elastic part alone is at most 4 and is not bounded by 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartialProbabilities {
    /// The channel `j` in which the collision starts.
    pub channel: AsymptoticChannel,
    /// `Σ_i |δ_ij - S_ij|²` over the channels `i` of the state of `j`, including changes of the
    /// partial wave.
    pub elastic: f64,
    /// `Σ_i |S_ij|²` over the open channels `i` of other states.
    pub inelastic: f64,
    /// Probability of the loss at short range, 0 if there is no reaction.
    pub reactive: f64,
}

/// The S matrix of the open channels of a collision, with elements `S_ij` from channel `j` to `i`.
///
/// Channels are numbered by their position among the open ones.
#[derive(Debug, Clone)]
pub struct SMatrix {
    s_matrix: Mat<c64>,
    channels: Vec<AsymptoticChannel>,
    entrance: usize,
    short_range: Option<Mat<c64>>,
    short_range_reflection: Option<Mat<c64>>,
}

impl SMatrix {
    /// Creates the S matrix of the open `channels` with the entrance channel `entrance`.
    ///
    /// # Panics
    ///
    /// Panics if `s_matrix` is not a square matrix of the size of `channels`.
    pub fn new(s_matrix: Mat<c64>, channels: Vec<AsymptoticChannel>, entrance: usize) -> Self {
        assert_eq!(s_matrix.nrows(), s_matrix.ncols(), "S-Matrix not a square matrix");
        assert_eq!(
            s_matrix.nrows(),
            channels.len(),
            "S-Matrix and number of open channels should be the same"
        );

        Self {
            s_matrix,
            channels,
            entrance,
            short_range: None,
            short_range_reflection: None,
        }
    }

    /// Adds the block `S_0` of the S matrix into the channels open at short range, where the flux
    /// is absorbed: `S_0,ij` is the amplitude from the open channel `j` to the short-range channel
    /// `i`.
    ///
    /// # Panics
    ///
    /// Panics if the number of columns of `short_range` differs from the number of channels.
    pub fn with_short_range(mut self, short_range: Mat<c64>) -> Self {
        assert_eq!(
            short_range.ncols(),
            self.channels.len(),
            "columns of the short-range block and number of open channels should be the same"
        );
        self.short_range = Some(short_range);

        self
    }

    /// Adds the block `S_00` of the S matrix between the channels open at short range, in the order
    /// of the rows of [`Self::short_range`]: `S_00,ij` is the amplitude of the wave that starts at
    /// short range in the channel `j` and returns there in the channel `i`.
    ///
    /// # Panics
    ///
    /// Panics if there is no block `S_0` or its number of rows is not the size of `reflection`.
    pub fn with_short_range_reflection(mut self, reflection: Mat<c64>) -> Self {
        let size = self.short_range.as_ref().expect("no short-range block S_0").nrows();
        assert_eq!(
            (reflection.nrows(), reflection.ncols()),
            (size, size),
            "size of the short-range reflection and number of short-range channels should be the same"
        );
        self.short_range_reflection = Some(reflection);

        self
    }

    /// Returns the S matrix of the solution `sol` of the coupled equations given by `w_matrix`,
    /// which has to be negligibly coupled at `sol.r`.
    ///
    /// # Panics
    ///
    /// Panics if the entrance channel is closed.
    pub fn from_log_deriv(sol: &Solution<LogDeriv<Matrix>>, w_matrix: &CollisionWMatrix<impl RCoupling>) -> SMatrix {
        Self::from_matching(&sol.sol.0, w_matrix.asymptote(), |channel| {
            channel.free_with_derivative(sol.r)
        })
    }

    /// Returns the S matrix of the Numerov solution `sol` of the coupled equations given by
    /// `w_matrix`, which has to be negligibly coupled at `sol.r - sol.dr`.
    ///
    /// # Panics
    ///
    /// Panics if the entrance channel is closed.
    pub fn from_ratio(sol: &Solution<Ratio<Matrix>>, w_matrix: &CollisionWMatrix<impl RCoupling>) -> SMatrix {
        let size = w_matrix.size();
        let r_last = sol.r;
        let r_prev_last = sol.r - sol.dr;

        let mut f_last = Matrix::zeros(size, size);
        w_matrix.value_inplace(r_last, &mut f_last);
        f_last *= sol.dr * sol.dr / 12.;
        f_last += w_matrix.id();

        let mut f_prev_last = Matrix::zeros(size, size);
        w_matrix.value_inplace(r_prev_last, &mut f_prev_last);
        f_prev_last *= sol.dr * sol.dr / 12.;
        f_prev_last += w_matrix.id();

        let wave_ratio = f_last.partial_piv_lu().inverse() * sol.sol.0.as_ref() * f_prev_last;

        Self::from_matching(&wave_ratio, w_matrix.asymptote(), |channel| {
            channel.free_at_two_points(r_prev_last, r_last)
        })
    }

    /// Returns the S matrix of the solution `ψ` known by the matrix `relation = B A⁻¹` in the
    /// propagation basis, where `A` and `B` are the two numbers of [`FreeSolutions`] for `ψ`, such
    /// as its value and derivative. `free` returns these numbers for the free solutions of a
    /// channel.
    ///
    /// With `ψ = J + N K`, where `J` and `N` are the regular and irregular free solutions,
    /// `B = relation A` gives `K = -(relation N_a - N_b)⁻¹ (relation J_a - J_b)`. The S matrix is
    /// `(1 - iK)⁻¹ (1 + iK)` with the open–open block of `K`.
    fn from_matching(
        relation: &Matrix,
        asymptote: &Asymptote,
        free: impl Fn(&AsymptoticChannel) -> FreeSolutions,
    ) -> SMatrix {
        let channels = AsymptoticChannels::new(asymptote);
        let free: Vec<_> = channels.iter().map(free).collect();

        let transformed;
        let relation = match asymptote.transformation() {
            Some(transformation) => {
                transformed = crate::transform_rev(relation, transformation);
                &transformed
            }
            None => relation,
        };

        let mismatch = |numbers: fn(&FreeSolutions) -> [f64; 2]| {
            Mat::from_fn(channels.len(), channels.len(), |i, j| {
                let [a, b] = numbers(&free[j]);
                relation[(i, j)] * a - if i == j { b } else { 0.0 }
            })
        };
        let k_matrix = -mismatch(|x| x.irregular).partial_piv_lu().inverse() * mismatch(|x| x.regular);

        let open_k = channels.open_block(k_matrix.as_ref());
        let ik = Mat::from_fn(open_k.nrows(), open_k.ncols(), |i, j| c64::new(0.0, open_k[(i, j)]));
        let id = Mat::<c64>::identity(ik.nrows(), ik.ncols());
        let s_matrix = (&id - &ik).partial_piv_lu().inverse() * (id + ik);

        SMatrix::new(s_matrix, channels.open_channels(), channels.open_entrance())
    }

    pub fn s_matrix(&self) -> MatRef<'_, c64> {
        self.s_matrix.as_ref()
    }

    pub fn entrance_number(&self) -> usize {
        self.entrance
    }

    pub fn entrance_momentum(&self) -> f64 {
        self.channels[self.entrance].momentum
    }

    /// Returns the open channels.
    pub fn channels(&self) -> &[AsymptoticChannel] {
        &self.channels
    }

    /// Returns the wave numbers of the channels.
    pub fn momenta(&self) -> Vec<f64> {
        self.channels.iter().map(|x| x.momentum).collect()
    }

    /// Returns the block `S_0` of the S matrix into the channels open at short range, `None` if no
    /// flux is absorbed there.
    ///
    /// The S matrix on all open channels, asymptotic and short-range, is unitary and, by
    /// time-reversal symmetry, symmetric. Its other off-diagonal block, the amplitudes from the
    /// short-range channels to the asymptotic ones, is therefore the transpose of `S_0`:
    /// `|S_0,ij|²` is the probability of the reaction from `j` into `i` and also that of the
    /// relaxation from `i` into `j`.
    pub fn short_range(&self) -> Option<MatRef<'_, c64>> {
        self.short_range.as_ref().map(|x| x.as_ref())
    }

    /// Returns the block `S_00` of the S matrix between the channels open at short range, `None` if
    /// it was not calculated.
    ///
    /// With `S` and `S_0` of the full absorption it gives those of a partial one, where the part
    /// `ρ` of the amplitude of the absorbed wave is reflected at short range:
    /// `S + S_0^T ρ (1 - S_00 ρ)⁻¹ S_0` and `sqrt(1 - |ρ|²) (1 - S_00 ρ)⁻¹ S_0`.
    pub fn short_range_reflection(&self) -> Option<MatRef<'_, c64>> {
        self.short_range_reflection.as_ref().map(|x| x.as_ref())
    }

    /// Returns the probability `Σ_i |S_0,ij|²` of the absorption at short range of a collision
    /// starting in the channel `j = channel`, 0 if no flux is absorbed.
    pub fn reactive_probability(&self, channel: usize) -> f64 {
        self.short_range
            .as_ref()
            .map_or(0.0, |x| x.col(channel).iter().map(|s| s.norm_sqr()).sum())
    }

    /// Returns the probabilities of the outcomes of a collision starting in `channel`.
    pub fn probabilities_from(&self, channel: usize) -> PartialProbabilities {
        let start = self.channels[channel];
        let mut probabilities = PartialProbabilities {
            channel: start,
            elastic: 0.0,
            inelastic: 0.0,
            reactive: self.reactive_probability(channel),
        };

        for (i, end) in self.channels.iter().enumerate() {
            let s_element = self.s_matrix[(i, channel)];

            if i == channel {
                probabilities.elastic += (1.0 - s_element).norm_sqr();
            } else if end.state == start.state {
                probabilities.elastic += s_element.norm_sqr();
            } else {
                probabilities.inelastic += s_element.norm_sqr();
            }
        }

        probabilities
    }

    /// Returns the probabilities of the outcomes of collisions starting in each channel of the
    /// entrance state, that is in each of its partial waves.
    pub fn entrance_probabilities(&self) -> Vec<PartialProbabilities> {
        let state = self.channels[self.entrance].state;

        (0..self.channels.len())
            .filter(|&j| self.channels[j].state == state)
            .map(|j| self.probabilities_from(j))
            .collect()
    }

    /// Returns the largest deviation from 1 of the total flux `Σ_i |S_ij|²` plus the reactive loss,
    /// over the channels `j`. It vanishes for an exact solution.
    pub fn flux_defect(&self) -> f64 {
        (0..self.channels.len())
            .map(|j| {
                let outgoing: f64 = (0..self.channels.len()).map(|i| self.s_matrix[(i, j)].norm_sqr()).sum();

                (outgoing + self.reactive_probability(j) - 1.0).abs()
            })
            .fold(0.0, f64::max)
    }

    pub fn scattering_length(&self) -> Complex64 {
        self.scattering_length_in(self.entrance)
    }

    /// Returns the contribution `π/k² |δ - S|²` of a single pair of channels to a cross section.
    pub fn cross_sect(&self, in_chan: usize, out_chan: usize) -> f64 {
        let s_element: Complex64 = self.s_matrix[(out_chan, in_chan)];
        let momentum = self.channels[in_chan].momentum;

        if in_chan == out_chan {
            PI / momentum.powi(2) * (1. - s_element).norm_sqr()
        } else {
            PI / momentum.powi(2) * s_element.norm_sqr()
        }
    }

    pub fn scattering_length_in(&self, channel: usize) -> Complex64 {
        let s_element: Complex64 = self.s_matrix[(channel, channel)];

        1.0 / Complex64::new(0.0, self.channels[channel].momentum) * (1.0 - s_element) / (1.0 + s_element)
    }

    /// Returns cross sections from entrance channel to every open channel
    pub fn cross_sects_entrance(&self) -> Vec<f64> {
        (0..self.channels.len()).map(|c| self.cross_sect(self.entrance, c)).collect()
    }

    /// Returns scattering lengths of all open channels.
    pub fn scattering_lengths(&self) -> Vec<Complex64> {
        (0..self.channels.len()).map(|c| self.scattering_length_in(c)).collect()
    }

    /// Returns matrix o_ij with elements being cross
    /// sections from i-th channel to j-th channel.
    pub fn cross_sects(&self) -> Mat<f64> {
        Mat::from_fn(self.channels.len(), self.channels.len(), |c, r| self.cross_sect(c, r))
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use single_chan::interaction::AsymptoteDep;

    use super::*;
    use crate::coupling::{
        CollisionParams,
        Levels,
    };

    const MASS: f64 = 1.5;
    const ENERGY: f64 = 0.7;

    /// No interaction, for the given number of channels.
    struct Free(usize);

    impl RCoupling for Free {
        fn value_inplace_add(&self, _r: f64, _channels: &mut Matrix) {}

        fn size(&self) -> usize {
            self.0
        }

        fn asymptote_dep(&self) -> AsymptoteDep {
            AsymptoteDep::Const
        }
    }

    /// Channels `l = 0` (open), `l = 0` (closed) and `l = 1` (open, entrance).
    fn levels() -> Levels {
        Levels {
            l: vec![0, 0, 1],
            asymptote: vec![0.4, 2.0, 0.1],
        }
    }

    fn params(entrance: usize) -> CollisionParams {
        CollisionParams::new(MASS, ENERGY, entrance)
    }

    /// `sqrt(2m |E - threshold|)` of the channels, with `E` measured from the last threshold.
    fn momenta() -> [f64; 3] {
        [0.4, 2.0, 0.1].map(|threshold: f64| (2.0 * MASS * (0.1 + ENERGY - threshold).abs()).sqrt())
    }

    /// A symmetric K matrix on all channels.
    fn k_matrix() -> Matrix {
        let k = [[0.8, -0.3, 0.5], [-0.3, 0.6, 0.2], [0.5, 0.2, -1.1]];

        Mat::from_fn(3, 3, |i, j| k[i][j])
    }

    /// Returns the value and the derivative of `J + N K` at `r` from the closed forms of the free
    /// solutions `J` and `N` of the channels of [`levels`].
    fn wave(r: f64) -> (Matrix, Matrix) {
        let [k0, kappa, k1] = momenta();
        let (sin, cos) = (k0 * r).sin_cos();
        let (x, (sin1, cos1)) = (k1 * r, (k1 * r).sin_cos());

        // [regular, its derivative, irregular, its derivative]
        let free = [
            [sin, k0 * cos, cos, -k0 * sin].map(|f| f / k0.sqrt()),
            [
                (kappa * r).sinh(),
                kappa * (kappa * r).cosh(),
                (-kappa * r).exp(),
                -kappa * (-kappa * r).exp(),
            ],
            [
                sin1 / x - cos1,
                k1 * (cos1 / x - sin1 / (x * x) + sin1),
                cos1 / x + sin1,
                k1 * (-sin1 / x - cos1 / (x * x) + cos1),
            ]
            .map(|f| f / k1.sqrt()),
        ];
        let combine = |regular: usize, irregular: usize| {
            let k = k_matrix();
            Mat::from_fn(3, 3, |i, j| {
                free[i][irregular] * k[(i, j)] + if i == j { free[i][regular] } else { 0.0 }
            })
        };

        (combine(0, 2), combine(1, 3))
    }

    /// Checks that `s` is the S matrix `(1 - iK)⁻¹ (1 + iK)` of [`k_matrix`] with entrance `l = 1`.
    fn assert_s_matrix(s: &SMatrix) {
        assert_eq!(s.entrance_number(), 1);
        assert_approx_eq!(s.momenta()[0], momenta()[0], 1e-14);
        assert_approx_eq!(s.momenta()[1], momenta()[2], 1e-14);
        assert_eq!(s.s_matrix().shape(), (2, 2));

        // the inverse of the 2 × 2 matrix `1 - iK` in closed form
        let k = k_matrix();
        let [a, b, d] = [k[(0, 0)], k[(0, 2)], k[(2, 2)]].map(|k| Complex64::new(0.0, k));
        let det = (1.0 - a) * (1.0 - d) - b * b;
        let expected = [
            [((1.0 - d) * (1.0 + a) + b * b) / det, 2.0 * b / det],
            [2.0 * b / det, ((1.0 - a) * (1.0 + d) + b * b) / det],
        ];
        for i in 0..2 {
            for j in 0..2 {
                let (s, expected) = (s.s_matrix()[(i, j)], expected[i][j]);
                assert!((s - expected).norm() < 1e-13, "({i}, {j}): {s} != {expected}");
            }
        }
    }

    /// A rotation that mixes all channels.
    fn rotation() -> Matrix {
        let plane = |p: usize, q: usize, angle: f64| {
            let mut mat = Matrix::identity(3, 3);
            mat[(p, p)] = angle.cos();
            mat[(q, q)] = angle.cos();
            mat[(p, q)] = -angle.sin();
            mat[(q, p)] = angle.sin();
            mat
        };

        plane(0, 1, 0.4) * plane(1, 2, 1.1) * plane(0, 2, -0.7)
    }

    /// The asymptotes with [`levels`] in the asymptotic eigenbasis and in a rotated basis, and the
    /// transformation of matrices from the first to the second.
    fn asymptotes() -> [(Asymptote, Matrix); 2] {
        let u = rotation();

        [
            (Asymptote::new_diagonal(levels(), params(2)), Matrix::identity(3, 3)),
            (Asymptote::new_general(levels(), u.clone(), params(2)), u),
        ]
    }

    #[test]
    fn test_from_log_deriv() {
        for (asymptote, u) in asymptotes() {
            let w_matrix = CollisionWMatrix::new(Free(3), asymptote);
            for r in [1.0, 2.7] {
                let (value, derivative) = wave(r);
                let log_deriv = derivative * value.partial_piv_lu().inverse();
                let sol = Solution {
                    r,
                    dr: 0.1,
                    sol: LogDeriv(crate::transform(&log_deriv, &u)),
                };

                assert_s_matrix(&SMatrix::from_log_deriv(&sol, &w_matrix));
            }
        }
    }

    #[test]
    fn test_from_ratio() {
        for (asymptote, u) in asymptotes() {
            let w_matrix = CollisionWMatrix::new(Free(3), asymptote);
            let dr = 0.3;
            // `1 + dr² W / 12`, the factor between the wave function and the Numerov function
            let numerov = |r: f64| {
                let mut w = Matrix::zeros(3, 3);
                w_matrix.value_inplace(r, &mut w);
                w_matrix.id() + w * (dr * dr / 12.0)
            };

            for r in [1.0, 2.7] {
                let ratio = wave(r).0 * wave(r - dr).0.partial_piv_lu().inverse();
                let ratio = numerov(r) * crate::transform(&ratio, &u) * numerov(r - dr).partial_piv_lu().inverse();
                let sol = Solution {
                    r,
                    dr,
                    sol: Ratio(ratio),
                };

                assert_s_matrix(&SMatrix::from_ratio(&sol, &w_matrix));
            }
        }
    }

    /// An S matrix of three channels, where channels 0 (entrance) and 2 are partial waves of one
    /// state, with the coupling angles `a` (0–2) and `b` (0–1) and the short-range loss `1 - η²`.
    fn three_channels(a: f64, b: f64, eta: f64) -> SMatrix {
        let channels = [(0, 7), (1, 3), (2, 7)].map(|(index, state)| AsymptoticChannel {
            index,
            state,
            l: index as u32,
            threshold: 0.0,
            momentum: 2.0,
            is_open: true,
        });
        // i sin on the off-diagonal of a plane makes it unitary and symmetric
        let plane = |q: usize, angle: f64| {
            let mut mat = Mat::<c64>::identity(3, 3);
            mat[(0, 0)] = c64::from(angle.cos());
            mat[(q, q)] = c64::from(angle.cos());
            mat[(0, q)] = c64::new(0.0, angle.sin());
            mat[(q, 0)] = c64::new(0.0, angle.sin());
            mat
        };
        let s_matrix = plane(2, a) * plane(1, b) * plane(2, a);
        let s_matrix = Mat::from_fn(3, 3, |i, j| eta * s_matrix[(i, j)]);

        // two short-range channels per open one, which share the loss
        let loss = (0.5 * (1.0 - eta * eta)).sqrt();
        let short_range = Mat::from_fn(6, 3, |i, j| if i / 2 == j { c64::new(0.0, loss) } else { c64::from(0.0) });

        SMatrix::new(s_matrix, channels.to_vec(), 0).with_short_range(short_range)
    }

    #[test]
    fn test_probabilities() {
        let (a, b): (f64, f64) = (0.4, 0.7);

        // coupled partial waves of one state only: S_00 = cos 2a, S_20 = i sin 2a
        let probabilities = three_channels(a, 0.0, 1.0).entrance_probabilities();
        assert_eq!(probabilities.iter().map(|p| p.channel.index).collect::<Vec<_>>(), [0, 2]);
        for p in probabilities {
            assert_approx_eq!(p.elastic, 2.0 - 2.0 * (2.0 * a).cos(), 1e-14);
            assert!(p.inelastic < 1e-30);
            assert!(p.reactive < 1e-30);
        }

        // S_10 = i sin b cos a, S_12 = -sin b sin a
        let [first, second] = three_channels(a, b, 0.8).entrance_probabilities()[..] else {
            panic!("two channels of the entrance state")
        };
        assert_approx_eq!(first.inelastic, (0.8 * b.sin() * a.cos()).powi(2), 1e-14);
        assert_approx_eq!(second.inelastic, (0.8 * b.sin() * a.sin()).powi(2), 1e-14);

        // Σ_i |δ_ij - S_ij|² = 1 - 2 Re S_jj + Σ_i |S_ij|²
        let s_00 = 0.8 * (a.cos().powi(2) * b.cos() - a.sin().powi(2));
        assert_approx_eq!(first.elastic + first.inelastic, 1.0 - 2.0 * s_00 + 0.64, 1e-14);
        assert_approx_eq!(first.reactive, 0.36, 1e-14);
    }

    #[test]
    fn test_flux_defect() {
        let s = three_channels(0.4, 0.7, 0.8);
        assert!(s.flux_defect() < 1e-15);

        // without the reaction the lost flux is the defect
        let lost = SMatrix::new(s.s_matrix().to_owned(), s.channels().to_vec(), 0);
        assert_approx_eq!(lost.flux_defect(), 0.36, 1e-14);
    }

    #[test]
    #[should_panic(expected = "Closed entrance channel")]
    fn test_closed_entrance() {
        let mut collision = params(2);
        collision.energy = -0.05;
        let w_matrix = CollisionWMatrix::new(Free(3), Asymptote::new_diagonal(levels(), collision));
        let sol = Solution {
            r: 1.0,
            dr: 0.1,
            sol: LogDeriv(Matrix::identity(3, 3)),
        };

        SMatrix::from_log_deriv(&sol, &w_matrix);
    }
}
