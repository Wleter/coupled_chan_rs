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

#[derive(Debug, Clone)]
pub struct SMatrix {
    s_matrix: Mat<c64>,
    momenta: Vec<f64>,
    entrance: usize,
}

impl SMatrix {
    pub fn new(s_matrix: Mat<c64>, momenta: Vec<f64>, entrance: usize) -> Self {
        assert_eq!(s_matrix.nrows(), s_matrix.ncols(), "S-Matrix not a square matrix");
        assert_eq!(
            s_matrix.nrows(),
            momenta.len(),
            "S-Matrix and number of open channel momenta should be the same"
        );

        Self {
            s_matrix,
            momenta,
            entrance,
        }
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

        SMatrix::new(s_matrix, channels.open_momenta(), channels.open_entrance())
    }

    pub fn s_matrix(&self) -> MatRef<'_, c64> {
        self.s_matrix.as_ref()
    }

    pub fn entrance_number(&self) -> usize {
        self.entrance
    }

    pub fn entrance_momentum(&self) -> f64 {
        self.momenta[self.entrance]
    }

    pub fn momenta(&self) -> &[f64] {
        &self.momenta
    }

    pub fn scattering_length(&self) -> Complex64 {
        let s_element: Complex64 = self.s_matrix[(self.entrance, self.entrance)];

        1.0 / Complex64::new(0.0, self.momenta[self.entrance]) * (1.0 - s_element) / (1.0 + s_element)
    }

    pub fn elastic_cross_sect(&self) -> f64 {
        let s_element: Complex64 = self.s_matrix[(self.entrance, self.entrance)];

        PI / self.momenta[self.entrance].powi(2) * (1.0 - s_element).norm_sqr()
    }

    pub fn inelastic_cross_sect(&self) -> f64 {
        let s_element: Complex64 = self.s_matrix[(self.entrance, self.entrance)];

        PI / self.momenta[self.entrance].powi(2) * (1.0 - s_element.norm_sqr())
    }

    pub fn inelastic_cross_sect_to(&self, channel: usize) -> f64 {
        let s_element: Complex64 = self.s_matrix[(self.entrance, channel)];

        PI / self.momenta[self.entrance].powi(2) * s_element.norm_sqr()
    }

    pub fn cross_sect(&self, in_chan: usize, out_chan: usize) -> f64 {
        let s_element: Complex64 = self.s_matrix[(in_chan, out_chan)];

        if in_chan == out_chan {
            PI / self.momenta[in_chan].powi(2) * (1. - s_element).norm_sqr()
        } else {
            PI / self.momenta[in_chan].powi(2) * s_element.norm_sqr()
        }
    }

    pub fn scattering_length_in(&self, channel: usize) -> Complex64 {
        let s_element: Complex64 = self.s_matrix[(channel, channel)];

        1.0 / Complex64::new(0.0, self.momenta[channel]) * (1.0 - s_element) / (1.0 + s_element)
    }

    /// Returns cross sections from entrance channel to every open channel
    pub fn cross_sects_entrance(&self) -> Vec<f64> {
        (0..self.momenta.len()).map(|c| self.cross_sect(self.entrance, c)).collect()
    }

    /// Returns scattering lengths of all open channels.
    pub fn scattering_lengths(&self) -> Vec<Complex64> {
        (0..self.momenta.len()).map(|c| self.scattering_length_in(c)).collect()
    }

    /// Returns matrix o_ij with elements being cross
    /// sections from i-th channel to j-th channel.
    pub fn cross_sects(&self) -> Mat<f64> {
        Mat::from_fn(self.momenta.len(), self.momenta.len(), |c, r| self.cross_sect(c, r))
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
