//! A diatomic rotor with spins, and its dressing by a static electric field, as factors of a
//! [`FactorSpace`].
//!
//! [`Rotor::push`] pushes the factors
//!
//! ```text
//! |s_r m⟩|i_ra m⟩|i_rb m⟩|n m_n⟩
//! ```
//!
//! of the electronic spin `s_r`, the nuclear spins `i_ra`, `i_rb` of the rotor atoms
//! ([`RotorSpins`]) and the rotation `n ≤ n_max` ([`RotorRotation`]). Their methods give the
//! operators of the internal structure without coupling constants.
//!
//! [`RotorRotation::dressing`] diagonalises a rotational Hamiltonian, such as rotation plus Stark,
//! separately for every `m_n` and gives the truncated field-dressed states `|ñ m_n⟩`
//! ([`DressedRotation`]), which can replace the rotation factor ([`FactorSpace::replaced`]).

use std::sync::Arc;

use hilbert_space::eigenstates::Eigenstates;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
    ProductState,
};
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};
use serde::Deserialize;
use spin_algebra::angular::Angular;
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::ops::{
    dot,
    dot_product_separation,
};
use spin_algebra::{
    Spin,
    SpinMagLike,
    get_spin_basis,
    get_spin_basis_iter,
};

use crate::atom::{
    AtomStructure,
    UncoupledAtom,
};
use crate::diatom::Atom;
use crate::operator_mel::{
    combined_projection,
    harmonic_component,
    rank_two_spin_product,
};

/// The spins of a diatomic rotor.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorRecipe {
    /// name of the rotor
    #[schemars(length(min = 1))]
    pub name: Box<str>,

    /// spin of the rotor
    #[schemars(with = "crate::HalfU32Scheme")]
    pub s: HalfU32,

    /// nuclear spin of the first atom
    #[schemars(with = "crate::HalfU32Scheme")]
    pub i_a: HalfU32,

    /// nuclear spin of the second atom
    #[schemars(with = "crate::HalfU32Scheme")]
    pub i_b: HalfU32,
}

impl RotorRecipe {
    /// Returns whether the rotor is a fermion: its total spin, from `s`, `i_a`, `i_b` and the
    /// integer rotation, is half-integer.
    pub fn is_fermion(&self) -> bool {
        !(self.s.double_value() + self.i_a.double_value() + self.i_b.double_value()).is_multiple_of(2)
    }
}

/// The spins of a rotor in the uncoupled states `|s_r m⟩|i_ra m⟩|i_rb m⟩`.
///
/// The nuclei are those of the rotor atoms [`Atom::A`] and [`Atom::B`].
#[derive(Debug, Clone, Copy)]
pub struct RotorSpins {
    pub s: FactorId<Spin>,
    pub i_a: FactorId<Spin>,
    pub i_b: FactorId<Spin>,
}

impl RotorSpins {
    /// Pushes the factors `|s_r m⟩`, `|i_ra m⟩`, `|i_rb m⟩` of `recipe` into `space`, in this
    /// order.
    pub fn push(space: &mut FactorSpace, recipe: &RotorRecipe) -> Self {
        let s = space.push_factor(get_spin_basis(recipe.s));
        let i_a = space.push_factor(get_spin_basis(recipe.i_a));
        let i_b = space.push_factor(get_spin_basis(recipe.i_b));

        Self { s, i_a, i_b }
    }

    /// Returns the nuclear spin of `atom`.
    pub fn i(&self, atom: Atom) -> FactorId<Spin> {
        match atom {
            Atom::A => self.i_a,
            Atom::B => self.i_b,
        }
    }

    /// Returns the projection `m_s + m_ia + m_ib` of the rotor spins in the product state `labels`.
    pub fn projection(&self, labels: ProductState) -> HalfI32 {
        labels[self.s].m + labels[self.i_a].m + labels[self.i_b].m
    }

    /// Names of the projections of the spins `s`, `i_a`, `i_b`.
    pub(crate) const PROJECTIONS: [&'static str; 3] = ["m_s", "m_i_a", "m_i_b"];

    /// Returns the nonzero spins, whose projections distinguish states of the rotor, with the names
    /// of the projections: `m_s`, `m_i_a`, `m_i_b`.
    pub(crate) fn nonzero(&self, space: &FactorSpace) -> Vec<(&'static str, FactorId<Spin>)> {
        (Self::PROJECTIONS.into_iter())
            .zip([self.s, self.i_a, self.i_b])
            .filter(|&(_, spin)| space.factor_labels(spin).len() > 1)
            .collect()
    }

    /// Returns the hyperfine operator `s_r · i` of the nucleus of `atom`.
    pub fn hifi(&self, atom: Atom) -> FactorOperator {
        self.spin_pair(atom).hifi()
    }

    /// Returns the electronic Zeeman operator `−s_rz`.
    pub fn zeeman_e(&self) -> FactorOperator {
        factor_diag_mel!([self.s], |[s]| -s.m.value())
    }

    /// Returns the nuclear Zeeman operator `−i_z` of the nucleus of `atom`.
    pub fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        self.spin_pair(atom).zeeman_n()
    }

    /// Returns the electronic spin and the nuclear spin of `atom` as an uncoupled atom.
    fn spin_pair(&self, atom: Atom) -> UncoupledAtom {
        UncoupledAtom {
            s: self.s,
            i: self.i(atom),
        }
    }
}

/// The rotation of a rotor in the states `|n m_n⟩`, `n ≤ n_max`.
#[derive(Debug, Clone, Copy)]
pub struct RotorRotation {
    pub n: FactorId<Angular>,
}

impl RotorRotation {
    /// Pushes the factor `|n m_n⟩` with `n = 0, …, n_max` into `space`, ordered by `n`.
    pub fn push(space: &mut FactorSpace, n_max: u32) -> Self {
        let n = space.push_factor((0..=n_max).flat_map(|n| get_spin_basis_iter(n).map(Angular::from)).collect());

        Self { n }
    }

    /// Returns the rotational energy operator `n²`.
    pub fn rot_energy(&self) -> FactorOperator {
        factor_diag_mel!([self.n], |[n]| n.squared())
    }

    /// Returns the centrifugal distortion operator `−n⁴`.
    pub fn rot_energy_distortion(&self) -> FactorOperator {
        factor_diag_mel!([self.n], |[n]| -n.squared().powi(2))
    }

    /// Returns the Stark operator `−cos θ` of a field along `z`, with `θ` the angle between the
    /// rotor axis and the field.
    ///
    /// The Stark Hamiltonian of a rotor with the dipole moment `μ` in the field `E` is
    /// `μ E (−cos θ)`; it conserves `m_n` and couples `n` to `n ± 1`.
    pub fn stark_effect(&self) -> FactorOperator {
        self.axis(0) * -1.0
    }

    /// Returns the spherical component `C^(1)_q(r̂)` of the rotor axis `r̂`, the dipole moment
    /// operator in units of the dipole moment.
    pub fn axis(&self, q: i32) -> FactorOperator {
        factor_mel!([self.n], |[n]| harmonic_component(n, 1, q.into()))
    }

    /// Returns the eigenstates `|ñ m_n⟩` of `hamiltonian` with `ñ ≤ n_tilde_max`, as a basis of the
    /// rotation factor in blocks of `m_n`; their labels are given by [`DressedRotation::labels`].
    ///
    /// `hamiltonian` acts on the rotation factor of `space` only and conserves `m_n`, for example
    /// `rot_energy() * b + stark_effect() * (μ E)`. It is diagonalised separately for every
    /// `m_n`, and the eigenstate of rank `k` in ascending energy is labelled `ñ = |m_n| + k`. The
    /// block of `m_n` has the states `n = |m_n|, …, n_max`, so at zero field `ñ = n`; for rotation
    /// plus Stark the label follows the field-free state as the field grows, because the block is
    /// tridiagonal in `n` and its levels do not cross. The dressed states are ordered by `m_n`,
    /// then by `ñ`.
    ///
    /// States with `ñ` close to `n_max` are distorted by the truncation of the rotation basis, so
    /// `n_max` should exceed `n_tilde_max` by enough to converge the kept states.
    ///
    /// # Panics
    ///
    /// Panics if the rotation factor is not a factor of `space`, a term of `hamiltonian` acts on
    /// another factor, or the eigendecomposition fails.
    pub fn dressing(&self, space: &FactorSpace, hamiltonian: &FactorOperator, n_tilde_max: u32) -> Eigenstates<HalfI32> {
        (self.states(space).eigenstates(hamiltonian))
            .truncated(|&m, rank, _| DressedRotation::new(m, rank).n_tilde <= n_tilde_max)
    }

    /// Returns all eigenstates `|ñ m_n⟩` of `hamiltonian`, those of [`Self::dressing`] with
    /// `ñ ≤ n_max`, with their energies.
    ///
    /// # Panics
    ///
    /// Panics under the conditions of [`Self::dressing`].
    pub fn dressed_energies(&self, space: &FactorSpace, hamiltonian: &FactorOperator) -> Vec<(DressedRotation, f64)> {
        let Eigenstates { basis, energies } = self.states(space).eigenstates(hamiltonian);

        DressedRotation::labels(&basis).into_iter().zip(energies).collect()
    }

    /// Returns the states of this rotation with the coefficients of `dressed`, states of the
    /// rotation `other` with the same labels, e.g. of the other one of two identical rotors.
    ///
    /// # Panics
    ///
    /// Panics if the rotation factor is not a factor of `space`, `dressed` is not a basis of the
    /// rotation factor of `other`, or that one has more states.
    pub(crate) fn dressed_alike(
        &self,
        space: &FactorSpace,
        other: &RotorRotation,
        dressed: &Basis<HalfI32>,
    ) -> Basis<HalfI32> {
        // the states of the factor in its order, so they are given by their index in it
        let states = Arc::new(space.subspace([self.n.erase()])).select_unblocked(|_| true);

        states.combined(dressed.blocks().iter().flat_map(|block| {
            (block.range()).map(|k| {
                (
                    *block.key(),
                    dressed.terms(k).map(|(x, c)| (x.index_of(other.n), c)).collect(),
                )
            })
        }))
    }

    /// Returns the states `|n m_n⟩` of the rotation alone, in blocks of `m_n`.
    fn states(&self, space: &FactorSpace) -> Basis<HalfI32> {
        Arc::new(space.subspace([self.n.erase()])).select(|_| true, |x| x[self.n].m)
    }
}

/// A field-dressed rotational state `|ñ m_n⟩`, a label of the states given by
/// [`RotorRotation::dressing`].
///
/// `ñ` is the field-free rotational quantum number `n` the state correlates with; it is not an
/// angular momentum, so the angular-momentum algebra of `spin_algebra` does not apply to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DressedRotation {
    pub n_tilde: u32,
    pub m: HalfI32,
}

impl DressedRotation {
    /// Creates the label of the state of rank `rank` in ascending energy among those of
    /// projection `m`.
    fn new(m: HalfI32, rank: usize) -> Self {
        let n_tilde = m.double_value().unsigned_abs() / 2 + rank as u32;

        Self { n_tilde, m }
    }

    /// Returns the labels of the states of `dressed`, a basis given by
    /// [`RotorRotation::dressing`].
    pub fn labels(dressed: &Basis<HalfI32>) -> Vec<Self> {
        (dressed.blocks().iter())
            .flat_map(|block| (0..block.len()).map(|rank| Self::new(*block.key(), rank)))
            .collect()
    }
}

/// A rotor with spins in the states `|s_r m⟩|i_ra m⟩|i_rb m⟩|n m_n⟩`.
#[derive(Debug, Clone, Copy)]
pub struct Rotor {
    pub spins: RotorSpins,
    pub rot: RotorRotation,
}

impl Rotor {
    /// Pushes the spin factors of `recipe` and then the rotation factor with `n ≤ n_max` into
    /// `space`.
    pub fn push(space: &mut FactorSpace, recipe: &RotorRecipe, n_max: u32) -> Self {
        let spins = RotorSpins::push(space, recipe);
        let rot = RotorRotation::push(space, n_max);

        Self { spins, rot }
    }

    /// Returns the total projection `m_s + m_ia + m_ib + m_n` in the product state `labels`.
    pub fn projection(&self, labels: ProductState) -> HalfI32 {
        self.spins.projection(labels) + labels[self.rot.n].m
    }

    /// Returns the electron spin–rotation operator `s_r · n`.
    pub fn spin_e_rot(&self) -> FactorOperator {
        spin_rot(self.spins.s, self.rot.n)
    }

    /// Returns the nuclear spin–rotation operator `i · n` of the nucleus of `atom`.
    pub fn spin_n_rot(&self, atom: Atom) -> FactorOperator {
        spin_rot(self.spins.i(atom), self.rot.n)
    }

    /// Returns the anisotropic hyperfine operator `(√6/3) [s_r ⊗ i]^(2) · C^(2)(r̂)` of the nucleus
    /// of `atom`, with `r̂` the rotor axis.
    pub fn aniso_hifi(&self, atom: Atom) -> FactorOperator {
        let (s, i, n) = (self.spins.s, self.spins.i(atom), self.rot.n);

        factor_mel!([s, i, n], |[s, i, n]| {
            f64::sqrt(6.0) / 3.0
                * dot_product_separation(
                    combined_projection(s, i),
                    n,
                    2,
                    |q| rank_two_spin_product(s, i, q),
                    |q| harmonic_component(n, 2, q),
                )
        })
    }
}

/// Returns `s · n` of the spin `s` and the rotor rotation `n`, both uncoupled.
fn spin_rot(s: FactorId<Spin>, n: FactorId<Angular>) -> FactorOperator {
    factor_mel!([s, n], |[s, n]| dot(s, n))
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use spin_algebra::{
        SpinLike,
        hu32,
    };

    use super::*;
    use crate::Parity;
    use crate::atom::AtomRecipe;
    use crate::rotor_atom::{
        RotorAtom,
        RotorAtomRecipe,
    };
    use crate::tram::{
        TRAMRecipe,
        TotalRotationRecipe,
    };

    fn recipe() -> RotorRecipe {
        RotorRecipe {
            name: "rotor".into(),
            s: hu32!(1 / 2),
            i_a: hu32!(1 / 2),
            i_b: hu32!(1),
        }
    }

    /// `⟨n' m'|cos θ|n m⟩ = δ_{m m'} √[((n + 1)² − m²) / ((2n + 1)(2n + 3))]` for `n' = n + 1`
    /// (Zare, Angular Momentum, eq. 3.124 with `C^(1)_0 = cos θ`), symmetric, zero otherwise.
    #[test]
    fn test_stark_effect() {
        let mut space = FactorSpace::new();
        let rot = RotorRotation::push(&mut space, 3);
        let labels: Vec<&Angular> = space.factor_labels(rot.n).collect();
        let stark = rot.stark_effect().factor_matrix(&space, rot.n.erase());

        assert_eq!(labels.len(), 16);
        for (i, bra) in labels.iter().enumerate() {
            for (j, ket) in labels.iter().enumerate() {
                let (n, n_bra, m) = (ket.l_value() as i32, bra.l_value() as i32, ket.m_value());
                let n_low = n.min(n_bra);
                let expected = if bra.m == ket.m && (n - n_bra).abs() == 1 {
                    -f64::sqrt(((n_low + 1).pow(2) - m * m) as f64 / ((2 * n_low + 1) * (2 * n_low + 3)) as f64)
                } else {
                    0.0
                };

                assert_approx_eq!(stark[(i, j)], expected, 1e-14, "bra = {bra:?}, ket = {ket:?}");
            }
        }
    }

    /// Without a field the dressed states are the field-free `|n m⟩` with `ñ = n`, ordered by
    /// `m`, then `ñ`, and truncated at `ñ ≤ 2`.
    #[test]
    fn test_dressing_zero_field() {
        let mut space = FactorSpace::new();
        let rot = RotorRotation::push(&mut space, 4);
        let dressed = rot.dressing(&space, &rot.rot_energy(), 2).basis;

        let expected: Vec<(u32, i32)> = vec![(2, -2), (1, -1), (2, -1), (0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2)];
        let labels: Vec<(u32, i32)> = (DressedRotation::labels(&dressed).iter())
            .map(|d| (d.n_tilde, d.m.double_value() / 2))
            .collect();
        assert_eq!(labels, expected);

        for (k, &(n_tilde, m)) in expected.iter().enumerate() {
            let terms: Vec<(Angular, f64)> = dressed.terms(k).map(|(x, coef)| (x[rot.n], coef)).collect();
            assert_eq!(terms, [(Angular::new(n_tilde, m), 1.0)]);
        }
    }

    /// In a weak field the energies of `n² + x (−cos θ)` are, to second order in `x`,
    /// `n(n + 1) + x² [n(n + 1) − 3m²] / [2 n(n + 1)(2n − 1)(2n + 3)]` for `n > 0` and `−x²/6` for
    /// `n = 0` (Townes and Schawlow, Microwave Spectroscopy, eq. 10-9); the operator is diagonal in
    /// the dressed states.
    #[test]
    fn test_dressing_weak_field() {
        let x = 1e-3;
        let mut space = FactorSpace::new();
        let rot = RotorRotation::push(&mut space, 8);
        let hamiltonian = rot.rot_energy() + rot.stark_effect() * x;
        let dressed = rot.dressing(&space, &hamiltonian, 3).basis;
        let energies = hamiltonian.assemble(&dressed);
        let labels = DressedRotation::labels(&dressed);
        assert_eq!(labels.len(), 16);

        for (i, label) in labels.iter().enumerate() {
            let n = label.n_tilde as f64;
            let m = (label.m.double_value() / 2) as f64;
            let second_order = if label.n_tilde == 0 {
                -x * x / 6.0
            } else {
                x * x * (n * (n + 1.0) - 3.0 * m * m) / (2.0 * n * (n + 1.0) * (2.0 * n - 1.0) * (2.0 * n + 3.0))
            };

            assert_approx_eq!(energies[(i, i)] - n * (n + 1.0), second_order, 1e-5, "{label:?}");
            for j in 0..labels.len() {
                if i != j {
                    assert!(energies[(i, j)].abs() < 1e-14, "{label:?}, {:?}", labels[j]);
                }
            }
        }
    }

    /// For `l = 0` and an atom without spins, the rotor–atom states `|(n 0) n m⟩` are the rotor
    /// states `|n m⟩` in the same order, so the operators built in the coupled basis of
    /// [`RotorAtom`] and in the uncoupled basis of [`Rotor`] are equal element by element.
    #[test]
    fn test_rotor_atom_equivalence() {
        let n_max = 2;
        let mut space = FactorSpace::new();
        let rotor = Rotor::push(&mut space, &recipe(), n_max);
        let basis = Arc::new(space).select_unblocked(|_| true);

        let mut space = FactorSpace::new();
        let rotor_atom = RotorAtom::push(
            &mut space,
            &RotorAtomRecipe {
                rotor: recipe(),
                atom: AtomRecipe {
                    name: "atom".into(),
                    s: hu32!(0),
                    i: hu32!(0),
                },
                tram: TRAMRecipe {
                    n_max,
                    l_max: Some(0),
                    n_tot: TotalRotationRecipe::UpToAllProjections(n_max),
                    parity: Parity::All,
                },
            },
        );
        let rotor_atom_basis = Arc::new(space).select_unblocked(|_| true);
        assert_eq!(basis.len(), rotor_atom_basis.len());

        let pairs = [
            ("rot_energy", rotor.rot.rot_energy(), rotor_atom.rot_energy()),
            ("spin_e_rot", rotor.spin_e_rot(), rotor_atom.spin_e_rot()),
            ("spin_n_rot A", rotor.spin_n_rot(Atom::A), rotor_atom.spin_n_rot(Atom::A)),
            ("spin_n_rot B", rotor.spin_n_rot(Atom::B), rotor_atom.spin_n_rot(Atom::B)),
            ("aniso_hifi A", rotor.aniso_hifi(Atom::A), rotor_atom.aniso_hifi(Atom::A)),
            ("aniso_hifi B", rotor.aniso_hifi(Atom::B), rotor_atom.aniso_hifi(Atom::B)),
        ];
        for (name, operator, reference) in pairs {
            let matrix = operator.assemble(&basis);
            let reference = reference.assemble(&rotor_atom_basis);
            assert!(reference.norm_max() > 0.1, "{name}");
            assert!((matrix - reference).norm_max() < 1e-14, "{name}");
        }

        for i in 0..basis.len() {
            assert_eq!(
                basis.element(i)[rotor.rot.n].m,
                rotor_atom_basis.element(i)[rotor_atom.tram].m(),
                "i = {i}"
            );
        }
    }
}
