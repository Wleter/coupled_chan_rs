//! Two atoms with relative orbital angular momentum `l`, as factors of a [`FactorSpace`].
//!
//! A diatom representation pushes its factors into a space ([`DiatomStructure::push`]), gives the
//! labels used to select and block a basis ([`DiatomStructure::projection`],
//! [`DiatomStructure::l`]) and the internal-structure operators of either atom, without coupling
//! constants (see [`crate::atom`]). Representations of the same recipe give the same spectrum.
//!
//! The representations, from fully uncoupled to fully coupled:
//!
//! | Type | States |
//! |---|---|
//! | [`UncoupledDiatom`] | `\|s_a m⟩\|i_a m⟩\|s_b m⟩\|i_b m⟩\|l m_l⟩` |
//! | [`CoupledFDiatom`] | `\|(s_a i_a) f_a m⟩\|(s_b i_b) f_b m⟩\|l m_l⟩` |
//! | [`CoupledSIDiatom`] | `\|(s_a s_b) S M_S⟩\|(i_a i_b) I M_I⟩\|l m_l⟩` |
//! | [`CoupledFTotDiatom`] | `\|((s_a s_b) S, (i_a i_b) I) F M_F⟩\|l m_l⟩` |
//! | [`CoupledDiatom`] | `\|(((s_a s_b) S, (i_a i_b) I) F, l) F_l M⟩` |
//!
//! # Examples
//!
//! The states with total projection `M = 1` of two atoms with spins `1/2`, blocked by `l`, and
//! the Hamiltonian of the hyperfine and Zeeman terms in that basis:
//!
//! ```
//! use std::sync::Arc;
//!
//! use atomic_systems::atom::AtomRecipe;
//! use atomic_systems::diatom::{
//!     Atom,
//!     CoupledSIDiatom,
//!     DiatomRecipe,
//!     DiatomStructure,
//! };
//! use cc_system::orbital_basis::OrbitalRecipe;
//! use hilbert_space::factor_space::FactorSpace;
//! use spin_algebra::{
//!     hi32,
//!     hu32,
//! };
//!
//! let atom = AtomRecipe {
//!     name: "atom".into(),
//!     s: hu32!(1 / 2),
//!     i: hu32!(1 / 2),
//! };
//! let recipe = DiatomRecipe {
//!     atom_a: atom.clone(),
//!     atom_b: atom,
//!     l: OrbitalRecipe::LMaxProjections(1),
//! };
//!
//! let mut space = FactorSpace::new();
//! let diatom = CoupledSIDiatom::push(&mut space, &recipe);
//! let basis = Arc::new(space).select(|x| diatom.projection(x) == hi32!(1), |x| diatom.l(x));
//!
//! let (a_hifi, b_field, g_e) = (1.0, 0.1, -2.0);
//! let hamiltonian = a_hifi * (diatom.hifi(Atom::A) + diatom.hifi(Atom::B))
//!     + b_field * g_e * (diatom.zeeman_e(Atom::A) + diatom.zeeman_e(Atom::B));
//! let blocks = hamiltonian.assemble_blocks(&basis);
//!
//! assert_eq!(basis.blocks().len(), 2);
//! assert_eq!(blocks[0].nrows(), 4);
//! ```

use cc_qol_utils::Pair;
use cc_system::orbital_basis::OrbitalRecipe;
use coupled_chan::DynInteraction;
use coupled_chan::dispersion::PowerLaw;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    ProductLabels,
};
use hilbert_space::operator::Braket;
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
    dot_product_separation,
    red_dot_product_factor,
    red_first_subsystem_mel_factor,
    red_reduced_harmonics_mel,
    red_second_subsystem_mel_factor,
    red_spin_mel,
    red_tensor_product_factor,
    wigner_eckart_dot_product_factor,
    wigner_eckart_factor,
};
use spin_algebra::{
    SpinLike,
    SpinMagLike,
    SpinPair,
    SpinPairMag,
    SpinType,
    get_spin_pair_basis,
    get_spin_pair_magnitudes,
    spin,
};
use unit_systems::CODATA_2022;

use crate::atom::{
    AtomRecipe,
    AtomStructure,
    CoupledAtom,
    TwiceSpin,
    UncoupledAtom,
};
use crate::interactions::Interactions;

/// Total electronic spin `(s_a s_b) S`.
pub type SpinSTot = SpinPairMag<HalfU32, HalfU32>;
/// Total nuclear spin `(i_a i_b) I`.
pub type SpinITot = SpinPairMag<HalfU32, HalfU32>;
/// Total spin `(S I) F`.
pub type SpinFTot = SpinPairMag<SpinSTot, SpinITot>;

/// The atoms of a diatom and the orbital angular momenta between them.
#[derive(Debug, Clone, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DiatomRecipe {
    /// internal structure of atom_a
    pub atom_a: AtomRecipe,
    /// internal structure of atom_b
    pub atom_b: AtomRecipe,
    /// angular momentum between atoms
    #[serde(default)]
    pub l: OrbitalRecipe,
}

impl DiatomRecipe {
    /// Returns whether the atoms are identical.
    pub fn is_homonuclear(&self) -> bool {
        self.atom_a == self.atom_b
    }
}

/// One of the two atoms of a diatom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Atom {
    A,
    B,
}

impl Atom {
    /// Returns `⟨(j_a j_b) J'||j_atom||(j_a j_b) J⟩`, the reduced element of the spin of this atom
    /// in a pair of spins of both atoms.
    fn red_spin_in_pair<S: SpinMagLike>(self, pair: Braket<SpinPairMag<S, S>>) -> f64 {
        match self {
            Atom::A => red_first_subsystem_mel_factor(pair, 1) * red_spin_mel(pair.bra.pair.0),
            Atom::B => red_second_subsystem_mel_factor(pair, 1) * red_spin_mel(pair.bra.pair.1),
        }
    }

    /// Returns `⟨(S I) F'||s_atom||(S I) F⟩`.
    fn red_s_in_f(self, f: Braket<SpinFTot>) -> f64 {
        red_first_subsystem_mel_factor(f, 1) * self.red_spin_in_pair(f.map(|f| f.pair.0))
    }

    /// Returns `⟨(S I) F'||i_atom||(S I) F⟩`.
    fn red_i_in_f(self, f: Braket<SpinFTot>) -> f64 {
        red_second_subsystem_mel_factor(f, 1) * self.red_spin_in_pair(f.map(|f| f.pair.1))
    }
}

/// A representation of the states of a diatom and the operators of the internal structure of its
/// atoms.
pub trait DiatomStructure {
    /// Pushes the factors of the diatom `recipe` into `space`.
    fn push(space: &mut FactorSpace, recipe: &DiatomRecipe) -> Self
    where
        Self: Sized;

    /// Returns the total projection, of the spins and `l`, in the product state `labels`.
    fn projection(&self, labels: ProductLabels) -> HalfI32;

    /// Returns the orbital angular momentum `l` in the product state `labels`.
    fn l(&self, labels: ProductLabels) -> u32;

    /// Returns the hyperfine operator `s · i` of `atom`.
    fn hifi(&self, atom: Atom) -> FactorOperator;

    /// Returns the electronic Zeeman operator `−s_z` of `atom`.
    fn zeeman_e(&self, atom: Atom) -> FactorOperator;

    /// Returns the nuclear Zeeman operator `−i_z` of `atom`.
    fn zeeman_n(&self, atom: Atom) -> FactorOperator;
}

/// A diatom as two atoms in the representation `A` and the orbital factor `|l m_l⟩`.
#[derive(Debug, Clone, Copy)]
pub struct AtomPair<A> {
    pub atom_a: A,
    pub atom_b: A,
    pub l: FactorId<Angular>,
}

/// The diatom in the states `|s_a m⟩|i_a m⟩|s_b m⟩|i_b m⟩|l m_l⟩`.
pub type UncoupledDiatom = AtomPair<UncoupledAtom>;

/// The diatom in the states `|(s_a i_a) f_a m⟩|(s_b i_b) f_b m⟩|l m_l⟩`.
pub type CoupledFDiatom = AtomPair<CoupledAtom>;

impl<A> AtomPair<A> {
    /// Returns the representation of `atom`.
    pub fn atom(&self, atom: Atom) -> &A {
        match atom {
            Atom::A => &self.atom_a,
            Atom::B => &self.atom_b,
        }
    }
}

impl<A: AtomStructure> DiatomStructure for AtomPair<A> {
    fn push(space: &mut FactorSpace, recipe: &DiatomRecipe) -> Self {
        let atom_a = A::push(space, &recipe.atom_a);
        let atom_b = A::push(space, &recipe.atom_b);
        let l = space.push_factor(recipe.l.basis());

        Self { atom_a, atom_b, l }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        self.atom_a.projection(labels) + self.atom_b.projection(labels) + labels[self.l].m
    }

    fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.l].l_value()
    }

    fn hifi(&self, atom: Atom) -> FactorOperator {
        self.atom(atom).hifi()
    }

    fn zeeman_e(&self, atom: Atom) -> FactorOperator {
        self.atom(atom).zeeman_e()
    }

    fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        self.atom(atom).zeeman_n()
    }
}

/// The diatom in the states `|(s_a s_b) S M_S⟩|(i_a i_b) I M_I⟩|l m_l⟩`.
#[derive(Debug, Clone, Copy)]
pub struct CoupledSIDiatom {
    pub s_tot: FactorId<TwiceSpin>,
    pub i_tot: FactorId<TwiceSpin>,
    pub l: FactorId<Angular>,
}

impl CoupledSIDiatom {
    /// Returns whether the product state `labels` exists for identical atoms.
    ///
    /// # Panics
    ///
    /// Panics if the atoms have different spins.
    pub fn allowed_for_identical_atoms(&self, labels: ProductLabels) -> bool {
        homo_nuclear_symmetry(
            labels[self.s_tot].as_spin_pair_mag(),
            labels[self.i_tot].as_spin_pair_mag(),
            labels[self.l].l_value(),
        )
    }

    /// Returns the projector on the states with total electronic spin `s_tot`.
    pub fn spin_projector(&self, s_tot: HalfU32) -> FactorOperator {
        factor_diag_mel!([self.s_tot], |[s]| if s.s() == s_tot { 1.0 } else { 0.0 })
    }

    /// Returns the second-order spin–orbit operator `√6 [s_a ⊗ s_b]^(2) · C^(2)(r̂)`, the angular
    /// part of the spin–spin dipole interaction.
    pub fn second_order_so(&self) -> FactorOperator {
        factor_mel!([self.s_tot, self.l], |[s, l]| {
            if s.bra.pair != s.ket.pair {
                return 0.0;
            }

            f64::sqrt(6.0)
                * dot_product_separation(
                    s,
                    l,
                    2,
                    |q| {
                        wigner_eckart_factor(s, spin!(2, q))
                            * red_tensor_product_factor(s.map(|s| s.as_spin_pair_mag()), 1, 1, 2)
                            * red_spin_mel(s.bra.pair.0)
                            * red_spin_mel(s.bra.pair.1)
                    },
                    |q| wigner_eckart_factor(l, spin!(2, q)) * red_reduced_harmonics_mel(l, 2),
                )
        })
    }
}

impl DiatomStructure for CoupledSIDiatom {
    fn push(space: &mut FactorSpace, recipe: &DiatomRecipe) -> Self {
        let s_tot = get_spin_pair_basis(get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s]));
        let i_tot = get_spin_pair_basis(get_spin_pair_magnitudes([recipe.atom_a.i], [recipe.atom_b.i]));

        Self {
            s_tot: space.push_factor(s_tot),
            i_tot: space.push_factor(i_tot),
            l: space.push_factor(recipe.l.basis()),
        }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.s_tot].m() + labels[self.i_tot].m() + labels[self.l].m
    }

    fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.l].l_value()
    }

    fn hifi(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.s_tot, self.i_tot], |[s_tot, i_tot]| {
            let s_tot_mag = s_tot.map(|x| x.as_spin_pair_mag());
            let i_tot_mag = i_tot.map(|x| x.as_spin_pair_mag());

            dot_product_separation(
                s_tot,
                i_tot,
                1,
                |q| wigner_eckart_factor(s_tot, spin!(1, q)) * atom.red_spin_in_pair(s_tot_mag),
                |q| wigner_eckart_factor(i_tot, spin!(1, q)) * atom.red_spin_in_pair(i_tot_mag),
            )
        })
    }

    fn zeeman_e(&self, atom: Atom) -> FactorOperator {
        zeeman_in_pair(self.s_tot, atom)
    }

    fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        zeeman_in_pair(self.i_tot, atom)
    }
}

/// Returns `−j_z` of the spin of `atom` in the factor `pair` of coupled spins of both atoms.
fn zeeman_in_pair(pair: FactorId<TwiceSpin>, atom: Atom) -> FactorOperator {
    factor_mel!([pair], |[pair]| {
        -wigner_eckart_factor(pair, spin!(1, 0)) * atom.red_spin_in_pair(pair.map(|x| x.as_spin_pair_mag()))
    })
}

/// The diatom in the states `|((s_a s_b) S, (i_a i_b) I) F M_F⟩|l m_l⟩`.
#[derive(Debug, Clone, Copy)]
pub struct CoupledFTotDiatom {
    pub f_tot: FactorId<SpinPair<SpinSTot, SpinITot>>,
    pub l: FactorId<Angular>,
}

impl CoupledFTotDiatom {
    /// Returns whether the product state `labels` exists for identical atoms.
    ///
    /// # Panics
    ///
    /// Panics if the atoms have different spins.
    pub fn allowed_for_identical_atoms(&self, labels: ProductLabels) -> bool {
        let f_tot = labels[self.f_tot];

        homo_nuclear_symmetry(f_tot.pair.0, f_tot.pair.1, labels[self.l].l_value())
    }
}

impl DiatomStructure for CoupledFTotDiatom {
    fn push(space: &mut FactorSpace, recipe: &DiatomRecipe) -> Self {
        let s_tot = get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s]);
        let i_tot = get_spin_pair_magnitudes([recipe.atom_a.i], [recipe.atom_b.i]);
        let f_tot = get_spin_pair_basis(get_spin_pair_magnitudes(s_tot, i_tot));

        Self {
            f_tot: space.push_factor(f_tot),
            l: space.push_factor(recipe.l.basis()),
        }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.f_tot].m() + labels[self.l].m
    }

    fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.l].l_value()
    }

    fn hifi(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.f_tot], |[f_tot]| {
            wigner_eckart_dot_product_factor(f_tot, 1)
                * atom.red_spin_in_pair(f_tot.map(|x| x.pair.0))
                * atom.red_spin_in_pair(f_tot.map(|x| x.pair.1))
        })
    }

    fn zeeman_e(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.f_tot], |[f_tot]| {
            -wigner_eckart_factor(f_tot, spin!(1, 0)) * atom.red_s_in_f(f_tot.map(|x| x.as_spin_pair_mag()))
        })
    }

    fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.f_tot], |[f_tot]| {
            -wigner_eckart_factor(f_tot, spin!(1, 0)) * atom.red_i_in_f(f_tot.map(|x| x.as_spin_pair_mag()))
        })
    }
}

/// The diatom in the states `|(((s_a s_b) S, (i_a i_b) I) F, l) F_l M⟩`, one factor.
///
/// The states contain all projections of `l`, whatever the variant of [`DiatomRecipe::l`]; only
/// its values of `l` are used.
#[derive(Debug, Clone, Copy)]
pub struct CoupledDiatom {
    pub fl_tot: FactorId<SpinPair<SpinFTot, u32>>,
}

impl CoupledDiatom {
    /// Returns whether the product state `labels` exists for identical atoms.
    ///
    /// # Panics
    ///
    /// Panics if the atoms have different spins.
    pub fn allowed_for_identical_atoms(&self, labels: ProductLabels) -> bool {
        let fl_tot = labels[self.fl_tot];

        homo_nuclear_symmetry(fl_tot.pair.0.pair.0, fl_tot.pair.0.pair.1, fl_tot.pair.1)
    }
}

impl DiatomStructure for CoupledDiatom {
    fn push(space: &mut FactorSpace, recipe: &DiatomRecipe) -> Self {
        let s_tot = get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s]);
        let i_tot = get_spin_pair_magnitudes([recipe.atom_a.i], [recipe.atom_b.i]);
        let f_tot = get_spin_pair_magnitudes(s_tot, i_tot);
        let fl_tot = get_spin_pair_basis(get_spin_pair_magnitudes(f_tot, recipe.l.magnitudes()));

        Self {
            fl_tot: space.push_factor(fl_tot),
        }
    }

    fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.fl_tot].m()
    }

    fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.fl_tot].pair.1
    }

    fn hifi(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.fl_tot], |[fl_tot]| {
            let fl_tot_mag = fl_tot.map(|x| x.as_spin_pair_mag());
            let f_tot_mag = fl_tot_mag.map(|x| x.pair.0);

            wigner_eckart_factor(fl_tot, spin!(0, 0))
                * red_first_subsystem_mel_factor(fl_tot_mag, 0)
                * red_dot_product_factor(f_tot_mag, 1)
                * atom.red_spin_in_pair(f_tot_mag.map(|x| x.pair.0))
                * atom.red_spin_in_pair(f_tot_mag.map(|x| x.pair.1))
        })
    }

    fn zeeman_e(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.fl_tot], |[fl_tot]| {
            let fl_tot_mag = fl_tot.map(|x| x.as_spin_pair_mag());

            -wigner_eckart_factor(fl_tot, spin!(1, 0))
                * red_first_subsystem_mel_factor(fl_tot_mag, 1)
                * atom.red_s_in_f(fl_tot_mag.map(|x| x.pair.0))
        })
    }

    fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        factor_mel!([self.fl_tot], |[fl_tot]| {
            let fl_tot_mag = fl_tot.map(|x| x.as_spin_pair_mag());

            -wigner_eckart_factor(fl_tot, spin!(1, 0))
                * red_first_subsystem_mel_factor(fl_tot_mag, 1)
                * atom.red_i_in_f(fl_tot_mag.map(|x| x.pair.0))
        })
    }
}

/// Returns the radial curve of [`CoupledSIDiatom::second_order_so`]: the magnetic dipole–dipole
/// coefficient `−α²/r³` of the electron spins, plus the effective second-order spin–orbit curve
/// `second_order_so` if given.
pub fn spin_spin_curve(second_order_so: Option<&Interactions>) -> DynInteraction {
    let dipole_term = PowerLaw::new(-CODATA_2022.fine_constant.powi(2), -3);

    match second_order_so {
        Some(second_order_so) => DynInteraction::new(Pair::new(dipole_term, second_order_so.interactions())),
        None => DynInteraction::new(dipole_term),
    }
}

/// Returns whether the state with total spins `s_tot`, `i_tot` and orbital angular momentum `l`
/// of two identical atoms is symmetric under their exchange for bosonic atoms, or antisymmetric
/// for fermionic ones.
///
/// # Panics
///
/// Panics if the two spins of `s_tot` or of `i_tot` differ, or a total spin exceeds the sum of its
/// two spins.
pub fn homo_nuclear_symmetry<S, I>(s_tot: SpinPairMag<S, S>, i_tot: SpinPairMag<I, I>, l: u32) -> bool
where
    S: SpinMagLike,
    I: SpinMagLike,
{
    assert_eq!(s_tot.pair.0, s_tot.pair.1, "Different spins in a homo nuclear system");
    assert_eq!(i_tot.pair.0, i_tot.pair.1, "Different spins in a homo nuclear system");

    let f = s_tot.pair.0.s() + i_tot.pair.0.s();
    let s_max = s_tot.pair.0.s() + s_tot.pair.1.s();
    let i_max = i_tot.pair.0.s() + i_tot.pair.1.s();

    let s_tot = s_tot.s();
    let i_tot = i_tot.s();
    assert!(s_max >= s_tot, "combined S is larger than s1 + s2");
    assert!(i_max >= i_tot, "combined I is larger than i1 + i2");

    let symmetry = (-1i32).pow(l + (s_max + i_max - s_tot - i_tot).double_value() / 2);

    match f.spin_type() {
        SpinType::Fermionic => symmetry == -1,
        SpinType::Bosonic => symmetry == 1,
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

    fn atom(s: HalfU32, i: HalfU32) -> AtomRecipe {
        AtomRecipe {
            name: format!("s = {s}, i = {i}").into(),
            s,
            i,
        }
    }

    /// The heteronuclear recipe with `s_a = 1/2`, `i_a = 1`, `s_b = 1/2`, `i_b = 1/2` and
    /// `l ≤ 1` with all projections.
    fn recipe() -> DiatomRecipe {
        DiatomRecipe {
            atom_a: atom(hu32!(1 / 2), hu32!(1)),
            atom_b: atom(hu32!(1 / 2), hu32!(1 / 2)),
            l: OrbitalRecipe::LMaxProjections(1),
        }
    }

    /// The diatom `recipe` pushed into a new space, and its basis of states with total projection
    /// `m` for which `filter` is true, blocked by `l`.
    fn diatom_basis<D: DiatomStructure>(
        recipe: &DiatomRecipe,
        m: HalfI32,
        filter: impl Fn(&D, ProductLabels) -> bool,
    ) -> (D, Basis<u32>) {
        let mut space = FactorSpace::new();
        let diatom = D::push(&mut space, recipe);
        let basis = Arc::new(space).select(|x| diatom.projection(x) == m && filter(&diatom, x), |x| diatom.l(x));

        (diatom, basis)
    }

    /// The eigenvalues of the hyperfine and Zeeman Hamiltonian of `diatom` in `basis`, ascending.
    fn levels(diatom: &impl DiatomStructure, basis: &Basis<u32>) -> Vec<f64> {
        let b_field = 0.7;
        let terms = [(Atom::A, 1.0, -2.0, 3.0), (Atom::B, 0.5, -1.0, 1.5)];
        let hamiltonian = terms
            .into_iter()
            .map(|(atom, a_hifi, g_e, g_n)| {
                a_hifi * diatom.hifi(atom) + b_field * g_e * diatom.zeeman_e(atom) + b_field * g_n * diatom.zeeman_n(atom)
            })
            .fold(FactorOperator::zero(), |sum, term| sum + term);

        let mut levels = hamiltonian
            .assemble(basis)
            .self_adjoint_eigenvalues(Side::Lower)
            .expect("the Hamiltonian is diagonalised");
        levels.sort_by(f64::total_cmp);

        levels
    }

    #[test]
    fn test_states() {
        let m = hi32!(3 / 2);
        let (_, uncoupled) = diatom_basis::<UncoupledDiatom>(&recipe(), m, |_, _| true);
        let (_, coupled_f) = diatom_basis::<CoupledFDiatom>(&recipe(), m, |_, _| true);
        let (si, coupled_si) = diatom_basis::<CoupledSIDiatom>(&recipe(), m, |_, _| true);
        let (_, coupled_f_tot) = diatom_basis::<CoupledFTotDiatom>(&recipe(), m, |_, _| true);
        let (_, coupled) = diatom_basis::<CoupledDiatom>(&recipe(), m, |_, _| true);

        for basis in [&uncoupled, &coupled_f, &coupled_si, &coupled_f_tot, &coupled] {
            assert_eq!(basis.len(), 16);
            assert_eq!(basis.blocks().len(), 2);
        }

        // s_tot varies fastest, then i_tot; the first state of total projection 3/2 with l = 0
        let half = hu32!(1 / 2);
        assert_eq!(coupled_si[(0, si.s_tot)], spin!((half, half), hu32!(1), hi32!(1)));
        assert_eq!(coupled_si[(0, si.i_tot)], spin!((hu32!(1), half), half, hi32!(1 / 2)));
        assert_eq!(coupled_si[(0, si.l)], Angular::new(0, 0));
    }

    #[test]
    fn test_identical_atoms() {
        let cases = [(hu32!(1), hi32!(1), 11, 28), (hu32!(3 / 2), hi32!(2), 13, 38)];
        for (i, m, f_tot_len, coupled_len) in cases {
            let atom = atom(hu32!(1 / 2), i);
            let recipe = DiatomRecipe {
                atom_a: atom.clone(),
                atom_b: atom,
                l: OrbitalRecipe::LMax(2),
            };

            let (_, coupled_si) = diatom_basis::<CoupledSIDiatom>(&recipe, m, CoupledSIDiatom::allowed_for_identical_atoms);
            let (_, coupled_f_tot) =
                diatom_basis::<CoupledFTotDiatom>(&recipe, m, CoupledFTotDiatom::allowed_for_identical_atoms);
            let (_, coupled) = diatom_basis::<CoupledDiatom>(&recipe, m, CoupledDiatom::allowed_for_identical_atoms);

            assert_eq!(coupled_si.len(), f_tot_len);
            assert_eq!(coupled_f_tot.len(), f_tot_len);
            assert_eq!(coupled.len(), coupled_len);
        }
    }

    /// The levels of the states of `recipe()` with total projection `m` in the representation `D`.
    fn levels_in<D: DiatomStructure>(m: HalfI32) -> Vec<f64> {
        let (diatom, basis) = diatom_basis::<D>(&recipe(), m, |_, _| true);

        levels(&diatom, &basis)
    }

    /// The largest relative deviation from the uncoupled levels is 8.7e-15.
    #[test]
    fn test_representations_agree() {
        for m in [hi32!(-3 / 2), hi32!(1 / 2), hi32!(3 / 2)] {
            let expected = levels_in::<UncoupledDiatom>(m);

            for levels in [
                levels_in::<CoupledFDiatom>(m),
                levels_in::<CoupledSIDiatom>(m),
                levels_in::<CoupledFTotDiatom>(m),
                levels_in::<CoupledDiatom>(m),
            ] {
                assert_approx_eq!(iter => expected.clone(), levels, 1e-13);
            }
        }
    }

    /// Agreement with the operators of `diatom_operators` in the same states.
    mod previous_operators {
        use cc_system::Operator;
        use cc_system::parameters::Parameters;
        use hilbert_space::faer::Mat;
        use hilbert_space::operator_diag_mel;
        use hilbert_space::space::{
            BasisElements,
            SpaceBasis,
        };
        use unit_systems::quantities::Scalar;
        use unit_systems::quantities::phys_quantities::{
            MagneticDipole,
            MagneticField,
        };

        use super::*;
        use crate::atom_operators::AtomParams;
        use crate::diatom_basis::{
            CoupledDiatomBasis,
            CoupledFDiatomBasis,
            CoupledFTotDiatomBasis,
            CoupledSIDiatomBasis,
            UncoupledDiatomBasis,
        };
        use crate::operator_mel::spin_projection_term_coupled;

        #[derive(Clone, cc_system::Parameters)]
        struct Params {
            b_field: Scalar<MagneticField>,
            #[parameter(nested)]
            atom_a: AtomParams,
            #[parameter(nested)]
            atom_b: AtomParams,
            g: Scalar<MagneticDipole>,
        }

        /// The total projection of the compared states.
        fn m() -> HalfI32 {
            hi32!(3 / 2)
        }

        fn assert_same(new: Mat<f64>, old: Operator) {
            assert_eq!((new.nrows(), new.ncols()), (old.nrows(), old.ncols()));
            for i in 0..new.nrows() {
                for j in 0..new.ncols() {
                    assert!(
                        (new[(i, j)] - old[(i, j)]).abs() <= 1e-15,
                        "element ({i}, {j}): {} vs {}",
                        new[(i, j)],
                        old[(i, j)]
                    );
                }
            }
        }

        /// The new basis of the states with total projection `M`, in enumeration order like the
        /// filtered basis of the previous API.
        fn unblocked<D: DiatomStructure>() -> (D, Basis<()>) {
            let mut space = FactorSpace::new();
            let diatom = D::push(&mut space, &recipe());
            let basis = Arc::new(space).select_unblocked(|x| diatom.projection(x) == m());

            (diatom, basis)
        }

        fn old_basis<D>(
            new: impl FnOnce(&mut SpaceBasis) -> D,
            filter: impl Fn(&D, hilbert_space::space::SpaceElement) -> bool,
        ) -> (D, BasisElements) {
            let mut basis = SpaceBasis::default();
            let diatom = new(&mut basis);
            let elements = basis.get_filtered_basis(|x| filter(&diatom, x));

            (diatom, elements)
        }

        #[test]
        fn test_uncoupled() {
            let ids = Params::ids();
            let (new, basis) = unblocked::<UncoupledDiatom>();
            let (old, elements) = old_basis(
                |b| UncoupledDiatomBasis::new(&recipe(), b),
                |d, x| d.filter(|((s1, i1), (s2, i2), l)| s1.m + i1.m + s2.m + i2.m + l.m == m())(x),
            );
            let e = elements.as_ref();

            assert_same(
                new.hifi(Atom::A).assemble(&basis),
                (old.atom_a.hifi(ids.atom_a.a_hifi).operator)(e),
            );
            assert_same(
                new.hifi(Atom::B).assemble(&basis),
                (old.atom_b.hifi(ids.atom_b.a_hifi).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::A).assemble(&basis),
                (old.atom_a.zeeman_e(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::B).assemble(&basis),
                (old.atom_b.zeeman_e(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::A).assemble(&basis),
                (old.atom_a.zeeman_n(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::B).assemble(&basis),
                (old.atom_b.zeeman_n(ids.b_field, ids.g).operator)(e),
            );
        }

        #[test]
        fn test_coupled_f() {
            let ids = Params::ids();
            let (new, basis) = unblocked::<CoupledFDiatom>();
            let (old, elements) = old_basis(
                |b| CoupledFDiatomBasis::new(&recipe(), b),
                |d, x| d.filter(|(f1, f2, l)| f1.m() + f2.m() + l.m == m())(x),
            );
            let e = elements.as_ref();

            assert_same(
                new.hifi(Atom::A).assemble(&basis),
                (old.atom_a.hifi(ids.atom_a.a_hifi).operator)(e),
            );
            assert_same(
                new.hifi(Atom::B).assemble(&basis),
                (old.atom_b.hifi(ids.atom_b.a_hifi).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::A).assemble(&basis),
                (old.atom_a.zeeman_e(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::B).assemble(&basis),
                (old.atom_b.zeeman_e(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::A).assemble(&basis),
                (old.atom_a.zeeman_n(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::B).assemble(&basis),
                (old.atom_b.zeeman_n(ids.b_field, ids.g).operator)(e),
            );
        }

        #[test]
        fn test_coupled_si() {
            let ids = Params::ids();
            let (new, basis) = unblocked::<CoupledSIDiatom>();
            let (old, elements) = old_basis(
                |b| CoupledSIDiatomBasis::new(&recipe(), b),
                |d, x| d.filter(|(s, i, l)| s.m() + i.m() + l.m == m())(x),
            );
            let e = elements.as_ref();

            assert_same(
                new.hifi(Atom::A).assemble(&basis),
                (old.hifi_a(ids.atom_a.a_hifi).operator)(e),
            );
            assert_same(
                new.hifi(Atom::B).assemble(&basis),
                (old.hifi_b(ids.atom_b.a_hifi).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::A).assemble(&basis),
                (old.zeeman_e_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::B).assemble(&basis),
                (old.zeeman_e_b(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::A).assemble(&basis),
                (old.zeeman_n_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::B).assemble(&basis),
                (old.zeeman_n_b(ids.b_field, ids.g).operator)(e),
            );
            assert_same(new.second_order_so().assemble(&basis), old.second_order_so()(e));

            for s_tot in get_spin_pair_magnitudes([hu32!(1 / 2)], [hu32!(1 / 2)]) {
                let old_projector = operator_diag_mel!(e, [old.s_tot], |[s]| spin_projection_term_coupled(s, s_tot));
                assert_same(new.spin_projector(s_tot.s()).assemble(&basis), old_projector);
            }
        }

        #[test]
        fn test_coupled_f_tot() {
            let ids = Params::ids();
            let (new, basis) = unblocked::<CoupledFTotDiatom>();
            let (old, elements) = old_basis(
                |b| CoupledFTotDiatomBasis::new(&recipe(), b),
                |d, x| d.filter(|(f, l)| f.m() + l.m == m())(x),
            );
            let e = elements.as_ref();

            assert_same(
                new.hifi(Atom::A).assemble(&basis),
                (old.hifi_a(ids.atom_a.a_hifi).operator)(e),
            );
            assert_same(
                new.hifi(Atom::B).assemble(&basis),
                (old.hifi_b(ids.atom_b.a_hifi).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::A).assemble(&basis),
                (old.zeeman_e_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::B).assemble(&basis),
                (old.zeeman_e_b(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::A).assemble(&basis),
                (old.zeeman_n_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::B).assemble(&basis),
                (old.zeeman_n_b(ids.b_field, ids.g).operator)(e),
            );
        }

        #[test]
        fn test_coupled() {
            let ids = Params::ids();
            let (new, basis) = unblocked::<CoupledDiatom>();
            let (old, elements) = old_basis(
                |b| CoupledDiatomBasis::new(&recipe(), b),
                |d, x| d.filter(|fl| fl.m() == m())(x),
            );
            let e = elements.as_ref();

            assert_same(
                new.hifi(Atom::A).assemble(&basis),
                (old.hifi_a(ids.atom_a.a_hifi).operator)(e),
            );
            assert_same(
                new.hifi(Atom::B).assemble(&basis),
                (old.hifi_b(ids.atom_b.a_hifi).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::A).assemble(&basis),
                (old.zeeman_e_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_e(Atom::B).assemble(&basis),
                (old.zeeman_e_b(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::A).assemble(&basis),
                (old.zeeman_n_a(ids.b_field, ids.g).operator)(e),
            );
            assert_same(
                new.zeeman_n(Atom::B).assemble(&basis),
                (old.zeeman_n_b(ids.b_field, ids.g).operator)(e),
            );
        }
    }
}
