//! Atoms with electronic spin `s` and nuclear spin `i` as factors of a [`FactorSpace`].
//!
//! An atom representation pushes its factors into a space and gives the operators of its internal
//! structure, without coupling constants: the Hamiltonian of an atom in a magnetic field `B` is
//!
//! ```text
//! H = a_hifi hifi + B g_e zeeman_e + B g_n zeeman_n,
//! ```
//!
//! with the hyperfine constant `a_hifi` and the g-factors `g_e`, `g_n` in magnetic dipole units
//! (`H_Z = −g μ B m`, `g` carrying its sign).

use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    ProductLabels,
};
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};
use serde::Deserialize;
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::ops::{
    dot,
    red_first_subsystem_mel_factor,
    red_second_subsystem_mel_factor,
    red_spin_mel,
    wigner_eckart_factor,
};
use spin_algebra::{
    Spin,
    SpinLike,
    SpinPair,
    get_spin_basis,
    get_spin_pair_basis,
    get_spin_pair_magnitudes,
    spin,
};

use crate::operator_mel::dot_coupled;

/// Two coupled spins `|(s1 s2) S M⟩`.
pub type TwiceSpin = SpinPair<HalfU32, HalfU32>;

/// The spins of an atom; atoms with equal recipes are identical.
#[derive(Debug, Clone, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct AtomRecipe {
    /// atom name
    #[schemars(length(min = 1))]
    pub name: Box<str>,
    /// atom electronic spin
    #[schemars(with = "crate::HalfU32Scheme")]
    pub s: HalfU32,
    /// atom nuclear spin
    #[schemars(with = "crate::HalfU32Scheme")]
    pub i: HalfU32,
}

/// A representation of the states of an atom and the operators of its internal structure.
pub trait AtomStructure {
    /// Pushes the factors of the atom with spins `recipe` into `space`.
    fn push(space: &mut FactorSpace, recipe: &AtomRecipe) -> Self
    where
        Self: Sized;

    /// Returns the projection `m_s + m_i` of the atom in the product state `labels`.
    fn projection(&self, labels: ProductLabels) -> HalfI32;

    /// Returns the hyperfine operator `s · i`.
    fn hifi(&self) -> FactorOperator;

    /// Returns the electronic Zeeman operator `−s_z`.
    fn zeeman_e(&self) -> FactorOperator;

    /// Returns the nuclear Zeeman operator `−i_z`.
    fn zeeman_n(&self) -> FactorOperator;
}

/// An atom in the uncoupled states `|s m_s⟩|i m_i⟩`, two factors.
#[derive(Debug, Clone, Copy)]
pub struct UncoupledAtom {
    pub s: FactorId<Spin>,
    pub i: FactorId<Spin>,
}

impl AtomStructure for UncoupledAtom {
    fn push(space: &mut FactorSpace, recipe: &AtomRecipe) -> Self {
        let s = space.push_factor(get_spin_basis(recipe.s));
        let i = space.push_factor(get_spin_basis(recipe.i));

        Self { s, i }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.s].m + labels[self.i].m
    }

    fn hifi(&self) -> FactorOperator {
        factor_mel!([self.s, self.i], |[s, i]| dot(s, i))
    }

    fn zeeman_e(&self) -> FactorOperator {
        factor_diag_mel!([self.s], |[s]| -s.m.value())
    }

    fn zeeman_n(&self) -> FactorOperator {
        factor_diag_mel!([self.i], |[i]| -i.m.value())
    }
}

/// An atom in the coupled states `|(s i) f m_f⟩`, one factor.
#[derive(Debug, Clone, Copy)]
pub struct CoupledAtom {
    pub f: FactorId<TwiceSpin>,
}

impl AtomStructure for CoupledAtom {
    fn push(space: &mut FactorSpace, recipe: &AtomRecipe) -> Self {
        let f = get_spin_pair_basis(get_spin_pair_magnitudes([recipe.s], [recipe.i]));

        Self { f: space.push_factor(f) }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.f].m()
    }

    fn hifi(&self) -> FactorOperator {
        factor_diag_mel!([self.f], |[f]| dot_coupled(f))
    }

    fn zeeman_e(&self) -> FactorOperator {
        factor_mel!([self.f], |[f]| {
            let f_mag = f.map(|x| x.as_spin_pair_mag());

            -wigner_eckart_factor(f, spin!(1, 0)) * red_first_subsystem_mel_factor(f_mag, 1) * red_spin_mel(f.bra.pair.0)
        })
    }

    fn zeeman_n(&self) -> FactorOperator {
        factor_mel!([self.f], |[f]| {
            let f_mag = f.map(|x| x.as_spin_pair_mag());

            -wigner_eckart_factor(f, spin!(1, 0)) * red_second_subsystem_mel_factor(f_mag, 1) * red_spin_mel(f.bra.pair.1)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cc_math_utils::assert_approx_eq;
    use hilbert_space::factor_space::Basis;
    use hilbert_space::faer::Side;
    use spin_algebra::{
        hi32,
        hu32,
    };

    use super::*;

    fn recipe() -> AtomRecipe {
        AtomRecipe {
            s: hu32!(1 / 2),
            i: hu32!(3 / 2),
            name: "test".into(),
        }
    }

    /// The atom pushed into a new space and its basis of states with projection `m`.
    fn atom_basis<A: AtomStructure>(m: HalfI32) -> (A, Basis<()>) {
        let mut space = FactorSpace::new();
        let atom = A::push(&mut space, &recipe());
        let basis = Arc::new(space).select_unblocked(|x| atom.projection(x) == m);

        (atom, basis)
    }

    /// The eigenvalues of the Hamiltonian of `atom` in `basis`, ascending.
    fn levels(atom: &impl AtomStructure, basis: &Basis<()>) -> Vec<f64> {
        let (a_hifi, b_field, g_e, g_n) = (1.5, 2.0, -2.0, 0.3);
        let hamiltonian = a_hifi * atom.hifi() + b_field * g_e * atom.zeeman_e() + b_field * g_n * atom.zeeman_n();

        let mut levels = hamiltonian
            .assemble(basis)
            .self_adjoint_eigenvalues(Side::Lower)
            .expect("the Hamiltonian is diagonalised");
        levels.sort_by(f64::total_cmp);

        levels
    }

    #[test]
    fn test_uncoupled_atom() {
        let (atom, basis) = atom_basis::<UncoupledAtom>(hi32!(1));

        assert_eq!(basis.len(), 2);
        assert_eq!(basis[(0, atom.s)], spin!(hu32!(1 / 2), hi32!(1 / 2)));
        assert_eq!(basis[(0, atom.i)], spin!(hu32!(3 / 2), hi32!(1 / 2)));
        assert_eq!(basis[(1, atom.s)], spin!(hu32!(1 / 2), hi32!(-1 / 2)));
        assert_eq!(basis[(1, atom.i)], spin!(hu32!(3 / 2), hi32!(3 / 2)));
    }

    #[test]
    fn test_coupled_atom() {
        let (atom, basis) = atom_basis::<CoupledAtom>(hi32!(1));

        assert_eq!(basis.len(), 2);
        let (s, i) = (hu32!(1 / 2), hu32!(3 / 2));
        assert_eq!(basis[(0, atom.f)], spin!((s, i), hu32!(1), hi32!(1)));
        assert_eq!(basis[(1, atom.f)], spin!((s, i), hu32!(2), hi32!(1)));
    }

    #[test]
    fn test_representations_agree() {
        for m in [hi32!(-2), hi32!(0), hi32!(1)] {
            let (uncoupled, uncoupled_basis) = atom_basis::<UncoupledAtom>(m);
            let (coupled, coupled_basis) = atom_basis::<CoupledAtom>(m);

            assert_approx_eq!(
                iter => levels(&uncoupled, &uncoupled_basis),
                levels(&coupled, &coupled_basis),
                1e-14
            );
        }
    }
}
