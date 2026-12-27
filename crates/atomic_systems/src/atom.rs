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
//!
//! [`atom_eigenstates`] gives the eigenstates of this Hamiltonian with the quantum numbers that
//! name them, for the names of asymptotic channels.

use std::sync::Arc;

use cc_system::ParticleState;
use hilbert_space::eigenstates::Eigenstates;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    ProductState,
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
    clebsch_gordan_coef,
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
use crate::particle::{
    ParticleEigenstate,
    numbered_states,
};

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
    fn projection(&self, labels: ProductState) -> HalfI32;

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

    fn projection(&self, labels: ProductState) -> HalfI32 {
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

    fn projection(&self, labels: ProductState) -> HalfI32 {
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

/// The factors of the operators of an [`AtomStructure`] in the Hamiltonian of the atom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomFactors {
    /// Factor `a_hifi` of [`AtomStructure::hifi`].
    pub hifi: f64,
    /// Factor `B g_e` of [`AtomStructure::zeeman_e`].
    pub zeeman_e: f64,
    /// Factor `B g_n` of [`AtomStructure::zeeman_n`].
    pub zeeman_n: f64,
}

/// An eigenstate of a separated atom in a magnetic field.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomEigenstate {
    /// The number of the level and the labels `f`, `m_f`, see [`atom_eigenstates`].
    pub state: ParticleState,
    pub energy: f64,
    /// Coefficients of the state in the products `|s m_s⟩|i m_i⟩` with `m_s + m_i = m_f`, as
    /// `(m_s, m_i, coefficient)`.
    pub amplitudes: Vec<(HalfI32, HalfI32, f64)>,
}

impl AtomEigenstate {
    /// Returns the projection `m_f` of the state.
    pub fn m_f(&self) -> HalfI32 {
        self.state.labels[1]
    }
}

/// Returns all eigenstates of the atom `recipe` with the Hamiltonian given by `factors`, in the
/// order of their levels ([`numbered_states`]).
///
/// The Hamiltonian is diagonalised separately for every `m_f`. A state is labelled by `m_f` and by
/// the `f` of the field-free state it correlates with: the states of one `m_f` have the order of
/// the hyperfine levels, ascending in `f` if `a_hifi ≥ 0` and descending if `a_hifi < 0`. The label
/// follows the state as the field changes, because for `a_hifi ≠ 0` the block of `m_f` is
/// tridiagonal in `m_s` with nonzero couplings, so its levels do not cross.
///
/// Without a field the states are `|(s i) f m_f⟩` with the phases of the Clebsch–Gordan
/// coefficients. In a field the sign of a state is fixed by making its largest coefficient in
/// these states positive.
///
/// # Panics
///
/// Panics if the eigendecomposition of the Hamiltonian fails.
pub fn atom_eigenstates(recipe: &AtomRecipe, factors: AtomFactors) -> Vec<AtomEigenstate> {
    let mut space = FactorSpace::new();
    let atom = CoupledAtom::push(&mut space, recipe);
    let hamiltonian = factors.hifi * atom.hifi() + factors.zeeman_e * atom.zeeman_e() + factors.zeeman_n * atom.zeeman_n();

    let Eigenstates { basis, energies } = Arc::new(space).select(|_| true, |x| x[atom.f].m()).eigenstates(&hamiltonian);

    let (s, i) = (recipe.s.double_value(), recipe.i.double_value());
    let eigenstates: Vec<ParticleEigenstate> = (basis.blocks().iter())
        .flat_map(|block| block.range().zip(0..).map(|(state, rank)| (*block.key(), state, 2 * rank)))
        .map(|(m, state, double_rank): (HalfI32, usize, u32)| {
            let double_f = if factors.hifi < 0.0 {
                s + i - double_rank
            } else {
                s.abs_diff(i).max(m.double_value().unsigned_abs()) + double_rank
            };

            ParticleEigenstate {
                energy: energies[state],
                projection: m,
                labels: vec![HalfI32::from_doubled(double_f as i32), m],
            }
        })
        .collect();

    (numbered_states(eigenstates.clone()).into_iter())
        .map(|state| {
            let index = (eigenstates.iter())
                .position(|x| x.labels == state.labels)
                .expect("the numbered states are the eigenstates");
            let amplitude = |m_s: Spin, m_i: Spin| {
                (basis.terms(index))
                    .map(|(x, coef)| coef * clebsch_gordan_coef(m_s, m_i, x[atom.f]))
                    .sum()
            };
            let amplitudes = (get_spin_basis(recipe.s).into_iter())
                .flat_map(|m_s| get_spin_basis(recipe.i).into_iter().map(move |m_i| (m_s, m_i)))
                .filter(|(m_s, m_i)| m_s.m + m_i.m == state.labels[1])
                .map(|(m_s, m_i)| (m_s.m, m_i.m, amplitude(m_s, m_i)))
                .collect();

            AtomEigenstate {
                state,
                energy: energies[index],
                amplitudes,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use hilbert_space::factor_space::Basis;
    use hilbert_space::faer::{
        Mat,
        Side,
    };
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
        assert_eq!(basis.element(0)[atom.s], spin!(hu32!(1 / 2), hi32!(1 / 2)));
        assert_eq!(basis.element(0)[atom.i], spin!(hu32!(3 / 2), hi32!(1 / 2)));
        assert_eq!(basis.element(1)[atom.s], spin!(hu32!(1 / 2), hi32!(-1 / 2)));
        assert_eq!(basis.element(1)[atom.i], spin!(hu32!(3 / 2), hi32!(3 / 2)));
    }

    #[test]
    fn test_coupled_atom() {
        let (atom, basis) = atom_basis::<CoupledAtom>(hi32!(1));

        assert_eq!(basis.len(), 2);
        let (s, i) = (hu32!(1 / 2), hu32!(3 / 2));
        assert_eq!(basis.element(0)[atom.f], spin!((s, i), hu32!(1), hi32!(1)));
        assert_eq!(basis.element(1)[atom.f], spin!((s, i), hu32!(2), hi32!(1)));
    }

    /// Without a hyperfine coupling the states and their labels are the limit of a weak positive
    /// one, with a field, where the levels of one `m_f` differ, and without, where all are equal.
    /// The states are compared up to a sign: in a field two of their coefficients in `|(s i) f
    /// m_f⟩` can be equally large, and then rounding decides which of them is made positive.
    #[test]
    fn test_eigenstates_without_hifi() {
        for (s, i) in [
            (hu32!(1 / 2), hu32!(3 / 2)),
            (hu32!(1), hu32!(1)),
            (hu32!(3 / 2), hu32!(1 / 2)),
        ] {
            let recipe = AtomRecipe {
                s,
                i,
                name: "test".into(),
            };
            for (zeeman_e, zeeman_n) in [(0.0, 0.0), (-2.0, 0.0), (-2.0, 1e-3)] {
                let sorted = |hifi| {
                    let factors = AtomFactors {
                        hifi,
                        zeeman_e,
                        zeeman_n,
                    };
                    let mut states = atom_eigenstates(&recipe, factors);
                    states.sort_by(|a, b| a.state.labels.cmp(&b.state.labels));

                    states
                };

                let (states, limit) = (sorted(0.0), sorted(1e-9));
                assert_eq!(states.len(), limit.len());
                for (a, b) in states.iter().zip(&limit) {
                    assert_eq!(a.state.labels, b.state.labels);
                    let overlap: f64 = a.amplitudes.iter().zip(&b.amplitudes).map(|(x, y)| x.2 * y.2).sum();
                    for (x, y) in a.amplitudes.iter().zip(&b.amplitudes) {
                        assert_eq!((x.0, x.1), (y.0, y.1));
                        assert!(
                            (x.2 - overlap.signum() * y.2).abs() < 1e-8,
                            "s = {s}, i = {i}, B g_e = {zeeman_e}: {a:?} != {b:?}"
                        );
                    }
                }
            }
        }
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

    fn labels(state: &AtomEigenstate) -> [HalfI32; 2] {
        state.state.labels[..].try_into().expect("an atom has two labels")
    }

    /// Energies by the Breit–Rabi formula for `s = 1/2`, whose upper sign belongs to the field-free
    /// level `f = i + 1/2`, for both signs of `a_hifi` from weak to strong fields.
    #[test]
    fn test_breit_rabi() {
        let i = 1.0;
        let recipe = AtomRecipe { i: hu32!(1), ..recipe() };

        for hifi in [1.5, -1.5] {
            for b_field in [0.0, 0.01, 1.0, 100.0] {
                let (zeeman_e, zeeman_n) = (-2.0 * b_field, 0.3 * b_field);
                let factors = AtomFactors {
                    hifi,
                    zeeman_e,
                    zeeman_n,
                };
                let states = atom_eigenstates(&recipe, factors);
                assert_eq!(states.len(), 6);

                let splitting = hifi * (i + 0.5);
                let x = (zeeman_n - zeeman_e) / splitting;
                for state in &states {
                    let [f, m] = labels(state).map(|x| x.value());
                    let root = if m.abs() == i + 0.5 {
                        1.0 + m.signum() * x
                    } else {
                        (1.0 + 4.0 * m * x / (2.0 * i + 1.0) + x * x).sqrt()
                    };
                    let sign = if f > i { 1.0 } else { -1.0 };
                    let expected = -splitting / (2.0 * (2.0 * i + 1.0)) - zeeman_n * m + sign * splitting / 2.0 * root;

                    assert_approx_eq!(state.energy, expected, 1e-13, "a = {hifi}, B = {b_field}, f = {f}, m = {m}");
                }
            }
        }
    }

    /// The amplitudes are orthonormal and satisfy `H v = E v` with the Hamiltonian of
    /// [`UncoupledAtom`], also for `s > 1/2`; levels are numbered in ascending energy.
    #[test]
    fn test_eigenstates_uncoupled() {
        let recipe = AtomRecipe {
            s: hu32!(3 / 2),
            ..recipe()
        };
        let mut space = FactorSpace::new();
        let atom = UncoupledAtom::push(&mut space, &recipe);
        let basis = Arc::new(space).select_unblocked(|_| true);

        for hifi in [1.5, -1.5] {
            let (zeeman_e, zeeman_n) = (-2.0, 0.3);
            let states = atom_eigenstates(
                &recipe,
                AtomFactors {
                    hifi,
                    zeeman_e,
                    zeeman_n,
                },
            );
            let hamiltonian = hifi * atom.hifi() + zeeman_e * atom.zeeman_e() + zeeman_n * atom.zeeman_n();
            let hamiltonian = hamiltonian.assemble(&basis);

            let vectors = Mat::from_fn(basis.len(), states.len(), |row, column| {
                let m = (basis.element(row)[atom.s].m, basis.element(row)[atom.i].m);
                let amplitude = states[column].amplitudes.iter().find(|x| (x.0, x.1) == m);
                amplitude.map_or(0.0, |x| x.2)
            });
            let energies = Mat::from_fn(states.len(), states.len(), |i, j| if i == j { states[i].energy } else { 0.0 });

            assert!((vectors.transpose() * &vectors - Mat::<f64>::identity(16, 16)).norm_max() < 1e-14);
            assert!((&hamiltonian * &vectors - &vectors * energies).norm_max() < 1e-13);
            assert!(states.is_sorted_by(|x, y| x.energy <= y.energy));
            assert!((0..).zip(&states).all(|(level, x)| x.state.level == level));
        }
    }

    /// Without a field the amplitudes are Clebsch–Gordan coefficients, also without the hyperfine
    /// coupling, and degenerate levels are numbered by `m_f`.
    #[test]
    fn test_zero_field() {
        let (s, i) = (hu32!(1 / 2), hu32!(3 / 2));

        for (hifi, f_order) in [(1.5, [1, 2]), (-1.5, [2, 1])] {
            let states = atom_eigenstates(&recipe(), field_free(hifi));
            let ordered: Vec<_> = states.iter().map(labels).collect();
            let expected: Vec<_> = (f_order.into_iter())
                .flat_map(|f| (-f..=f).map(move |m| [f, m].map(HalfI32::from)))
                .collect();
            assert_eq!(ordered, expected);
        }

        for hifi in [1.5, 0.0, -1.5] {
            for state in atom_eigenstates(&recipe(), field_free(hifi)) {
                let [f, m] = labels(&state);
                let f = spin!(HalfU32::from_doubled(f.double_value() as u32), m);
                for &(m_s, m_i, amplitude) in &state.amplitudes {
                    let expected = clebsch_gordan_coef(spin!(s, m_s), spin!(i, m_i), f);
                    assert_approx_eq!(amplitude, expected, 1e-14, "a = {hifi}, f = {f:?}");
                }
            }
        }
    }

    fn field_free(hifi: f64) -> AtomFactors {
        AtomFactors {
            hifi,
            zeeman_e: 0.0,
            zeeman_n: 0.0,
        }
    }
}
