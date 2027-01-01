//! Microwave fields that dress the rotation of polar molecules, with their photons as factors of a
//! [`FactorSpace`].
//!
//! [`MicrowaveField::push`] pushes the factor `|N⟩` of the number of photons of a field, relative
//! to the large number in the undisturbed field. All molecules share the photons of a field, and
//! every field has a factor of its own, so fields of different frequencies are described together.
//! The Hamiltonian of a field of the frequency `ω` and the Rabi frequency `Ω` is, in atomic units,
//!
//! ```text
//! ω N − (√3 / 2) Ω Σ_X [d_X a + d_X† a†],    d_X = Σ_q c_q C^(1)_q(r̂_X),
//! ```
//!
//! with the axes `r̂_X` of the molecules, the components `c_q` of the [`Polarization`] and
//! `⟨N − 1|a|N⟩ = 1`, as the number of photons in the field is large (Karman, Hutson, Phys. Rev.
//! Lett. 121, 163401 (2018), <https://doi.org/10.1103/PhysRevLett.121.163401>). Its operators are
//! [`MicrowaveField::photons`] and [`MicrowaveField::coupling`]. Both the absorption and the
//! emission of a photon are included for every change of `n`, without the rotating-wave
//! approximation.
//!
//! The Rabi frequency is `Ω = μ F / √3` of a molecule with the dipole moment `μ` in the field of
//! amplitude `F`. The transition `n = 0 → 1` then has the coupling `Ω / 2`, and the states dressed
//! on resonance are split by `Ω`.

use std::ops::RangeInclusive;

use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
};
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};

use crate::rotor::RotorRotation;

/// The polarization of a microwave field: a normalised real combination of `σ−`, `π` and `σ+`
/// relative to the `z` axis.
///
/// Absorption of a photon changes the projection `m_n` of a molecule by `q` with the amplitude
/// `c_q`, `q = −1, 0, 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Polarization {
    /// The components `c_−1`, `c_0`, `c_1`.
    components: [f64; 3],
}

impl Polarization {
    /// Circular polarization, absorption of a photon raises `m_n` by 1.
    pub const SIGMA_PLUS: Self = Self {
        components: [0.0, 0.0, 1.0],
    };

    /// Circular polarization, absorption of a photon lowers `m_n` by 1.
    pub const SIGMA_MINUS: Self = Self {
        components: [1.0, 0.0, 0.0],
    };

    /// Linear polarization along `z`.
    pub const PI: Self = Self {
        components: [0.0, 1.0, 0.0],
    };

    /// Creates the polarization with the components `[c_−1, c_0, c_1]`.
    ///
    /// # Panics
    ///
    /// Panics if the sum of the squared components differs from 1 by more than `1e-12`.
    pub fn new(components: [f64; 3]) -> Self {
        let norm: f64 = components.iter().map(|c| c * c).sum();
        assert!((norm - 1.0).abs() <= 1e-12, "polarization {components:?} is not normalised");

        Self { components }
    }

    /// Creates the elliptical polarization `σ+ cos ξ − σ− sin ξ` in the `xy` plane, with the
    /// ellipticity angle `xi` in radians: circular `σ+` for `ξ = 0`, linear along `x` for
    /// `ξ = π / 4`.
    pub fn elliptical(xi: f64) -> Self {
        Self {
            components: [-xi.sin(), 0.0, xi.cos()],
        }
    }

    /// Returns the nonzero components as pairs `(q, c_q)`.
    pub fn components(&self) -> impl Iterator<Item = (i32, f64)> {
        (-1..=1).zip(self.components).filter(|&(_, c)| c != 0.0)
    }
}

/// The photons of a microwave field in the states `|N⟩`.
#[derive(Debug, Clone, Copy)]
pub struct MicrowaveField {
    /// Number of photons relative to that in the undisturbed field, negative for absorbed photons.
    pub photon_number: FactorId<i32>,
}

impl MicrowaveField {
    /// Pushes the factor `|N⟩` with `N` in `photon_numbers` into `space`, in ascending order.
    pub fn push(space: &mut FactorSpace, photon_numbers: RangeInclusive<i32>) -> Self {
        let photon_number = space.push_factor(photon_numbers.collect());

        Self { photon_number }
    }

    /// Returns the operator `N`, the energy of the photons in units of the frequency of the field.
    pub fn photons(&self) -> FactorOperator {
        factor_diag_mel!([self.photon_number], |[n]| f64::from(n))
    }

    /// Returns the coupling `−(√3 / 2) (d a + d† a†)` of `rotation` to the field of the given
    /// `polarization`, in units of the Rabi frequency `Ω = μ F / √3`, with
    /// `d = Σ_q c_q C^(1)_q(r̂)` and `r̂` the rotor axis.
    ///
    /// The coupling of a pair is the sum of those of its molecules.
    pub fn coupling(&self, rotation: &RotorRotation, polarization: Polarization) -> FactorOperator {
        let absorption = self.photon_change(-1);
        let emission = self.photon_change(1);

        let mut operator = FactorOperator::zero();
        for (q, c) in polarization.components() {
            let coef = -f64::sqrt(3.0) / 2.0 * c;
            // (C^(1)_q)† = (−1)^q C^(1)_−q
            operator += rotation.axis(q).tensor(&absorption) * coef;
            operator += rotation.axis(-q).tensor(&emission) * (coef * (-1f64).powi(q));
        }

        operator
    }

    /// Returns the operator `Σ_N |N + change⟩⟨N|`.
    fn photon_change(&self, change: i32) -> FactorOperator {
        factor_mel!([self.photon_number], |[n]| if n.bra == n.ket + change { 1.0 } else { 0.0 })
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{
        FRAC_PI_4,
        SQRT_2,
    };
    use std::sync::Arc;

    use cc_math_utils::assert_approx_eq;
    use hilbert_space::factor_space::ProductState;
    use hilbert_space::faer::{
        Mat,
        Side,
        mat,
    };

    use super::*;

    /// A rotor and the photons of two fields.
    struct Dressed {
        space: Arc<FactorSpace>,
        rotation: RotorRotation,
        fields: [MicrowaveField; 2],
    }

    impl Dressed {
        fn new(n_max: u32) -> Self {
            let mut space = FactorSpace::new();
            let rotation = RotorRotation::push(&mut space, n_max);
            let fields = [(); 2].map(|_| MicrowaveField::push(&mut space, -2..=0));

            Self {
                space: Arc::new(space),
                rotation,
                fields,
            }
        }

        /// Returns `(n, m_n, N_0, N_1)`.
        fn labels(&self, x: ProductState) -> (i32, i32, i32, i32) {
            let n = x[self.rotation.n];
            let [n_0, n_1] = self.fields.map(|field| x[field.photon_number]);

            (n.l_value() as i32, n.m_value(), n_0, n_1)
        }

        /// Returns the matrix of `operator` in the product states `states`, in their order.
        fn matrix(&self, operator: &FactorOperator, states: &[(i32, i32, i32, i32)]) -> Mat<f64> {
            let basis = self.space.select_unblocked(|x| states.contains(&self.labels(x)));
            let matrix = operator.assemble(&basis);
            let order: Vec<usize> = (states.iter())
                .map(|state| (basis.elements()).position(|x| self.labels(x) == *state).unwrap())
                .collect();

            Mat::from_fn(states.len(), states.len(), |i, j| matrix[(order[i], order[j])])
        }
    }

    fn energies(matrix: &Mat<f64>) -> Vec<f64> {
        matrix.self_adjoint_eigenvalues(Side::Lower).unwrap()
    }

    /// The states `|0 0⟩|0⟩` and `|1 m⟩|−1⟩` in a field of the polarization `m`, detuned by `Δ`
    /// from the transition at `2B`, have the energies `[−Δ ± √(Ω² + Δ²)] / 2`.
    #[test]
    fn test_one_field() {
        let dressed = Dressed::new(1);
        let (rot_const, rabi) = (1.0, 0.3);
        let polarizations = [
            (-1, Polarization::SIGMA_MINUS),
            (0, Polarization::PI),
            (1, Polarization::SIGMA_PLUS),
        ];

        for (m, polarization) in polarizations {
            for detuning in [-0.2, 0.0, 0.5] {
                let field = dressed.fields[0];
                let hamiltonian = dressed.rotation.rot_energy() * rot_const
                    + field.photons() * (2.0 * rot_const + detuning)
                    + field.coupling(&dressed.rotation, polarization) * rabi;
                let energies = energies(&dressed.matrix(&hamiltonian, &[(0, 0, 0, 0), (1, m, -1, 0)]));

                let splitting = f64::hypot(rabi, detuning);
                for (energy, sign) in energies.into_iter().zip([-1.0, 1.0]) {
                    let expected = (-detuning + sign * splitting) / 2.0;
                    assert_approx_eq!(energy, expected, 1e-14, "m = {m}, detuning = {detuning}");
                }
            }
        }
    }

    /// The states `|0 0⟩|0 0⟩`, `|1 1⟩|−1 0⟩`, `|1 0⟩|0 −1⟩` in the fields `σ+` and `π` have the
    /// detunings on the diagonal and halves of the Rabi frequencies as couplings (Karman et al.,
    /// PRX Quantum 6, 020358 (2025), eq. 19). The energies do not depend on the signs of the
    /// couplings.
    #[test]
    fn test_two_fields() {
        let dressed = Dressed::new(1);
        let rot_const = 1.0;
        let [sigma, pi] = dressed.fields;
        let (rabi_sigma, rabi_pi, detuning_sigma, detuning_pi) = (0.1, 0.07, 0.06, 0.11);

        let hamiltonian = dressed.rotation.rot_energy() * rot_const
            + sigma.photons() * (2.0 * rot_const + detuning_sigma)
            + pi.photons() * (2.0 * rot_const + detuning_pi)
            + sigma.coupling(&dressed.rotation, Polarization::SIGMA_PLUS) * rabi_sigma
            + pi.coupling(&dressed.rotation, Polarization::PI) * rabi_pi;
        let actual = dressed.matrix(&hamiltonian, &[(0, 0, 0, 0), (1, 1, -1, 0), (1, 0, 0, -1)]);

        let expected = mat![
            [0.0, rabi_sigma / 2.0, rabi_pi / 2.0],
            [rabi_sigma / 2.0, -detuning_sigma, 0.0],
            [rabi_pi / 2.0, 0.0, -detuning_pi],
        ];
        for (energy, expected) in energies(&actual).into_iter().zip(energies(&expected)) {
            assert_approx_eq!(energy, expected, 1e-13);
        }
    }

    /// In an elliptical field `|0 0⟩` is coupled only to the state `cos ξ |1 1⟩ − sin ξ |1 −1⟩`, by
    /// `Ω / 2`, and not to the orthogonal one nor to `|1 0⟩`.
    #[test]
    fn test_elliptical() {
        let dressed = Dressed::new(1);
        for xi in [0.0, 0.05, FRAC_PI_4, 1.2] {
            let coupling = dressed.fields[0].coupling(&dressed.rotation, Polarization::elliptical(xi));
            let states = [(0, 0, 0, 0), (1, 1, -1, 0), (1, -1, -1, 0), (1, 0, -1, 0)];
            let matrix = dressed.matrix(&coupling, &states);

            let (plus, minus) = (matrix[(1, 0)], matrix[(2, 0)]);
            let bright = xi.cos() * plus - xi.sin() * minus;
            let dark = xi.sin() * plus + xi.cos() * minus;
            assert_approx_eq!(bright.abs(), 0.5, 1e-14, "xi = {xi}");
            assert!(dark.abs() < 1e-15, "xi = {xi}: {dark:e}");
            assert_eq!(matrix[(3, 0)], 0.0);
        }
    }

    /// The coupling is symmetric, changes `N` by 1 and leaves the other field alone. A component
    /// `q` alone conserves `m_n + q N`, an elliptical polarization only its parity, and one with
    /// `π` and `σ` components neither.
    #[test]
    fn test_conservation() {
        let dressed = Dressed::new(2);
        let basis = dressed.space.select_unblocked(|_| true);
        let labels: Vec<_> = basis.elements().map(|x| dressed.labels(x)).collect();

        // polarization, `q` and the changes of `m_n + q N` that occur
        let cases: [(Polarization, i32, &[i32]); 5] = [
            (Polarization::SIGMA_PLUS, 1, &[0]),
            (Polarization::SIGMA_MINUS, -1, &[0]),
            (Polarization::PI, 0, &[0]),
            (Polarization::elliptical(0.3), 1, &[-2, 0, 2]),
            (Polarization::new([0.0, 0.6, 0.8]), 1, &[-1, 0, 1]),
        ];
        for (polarization, q, expected) in cases {
            let coupling = dressed.fields[0].coupling(&dressed.rotation, polarization).assemble(&basis);
            assert!((&coupling - coupling.transpose()).norm_max() < 1e-15, "{polarization:?}");

            let mut changes = vec![];
            for (i, bra) in labels.iter().enumerate() {
                for (j, ket) in labels.iter().enumerate() {
                    if coupling[(i, j)] != 0.0 {
                        assert_eq!(((bra.2 - ket.2).abs(), bra.3), (1, ket.3));
                        changes.push(bra.1 + q * bra.2 - ket.1 - q * ket.2);
                    }
                }
            }
            changes.sort();
            changes.dedup();
            assert_eq!(changes, expected, "{polarization:?}");
        }
    }

    #[test]
    fn test_polarization() {
        assert_eq!(Polarization::elliptical(0.0).components().collect::<Vec<_>>(), [(1, 1.0)]);
        assert_eq!(Polarization::new([0.0, 1.0, 0.0]), Polarization::PI);

        let linear = Polarization::elliptical(FRAC_PI_4);
        for ((q, c), expected) in linear.components().zip([(-1, -1.0 / SQRT_2), (1, 1.0 / SQRT_2)]) {
            assert_eq!(q, expected.0);
            assert_approx_eq!(c, expected.1, 1e-15);
        }
    }

    #[test]
    #[should_panic(expected = "is not normalised")]
    fn test_polarization_not_normalised() {
        Polarization::new([0.0, 1.0, 0.1]);
    }
}
