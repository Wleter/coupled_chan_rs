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

use cc_system::{
    GraphBuilder,
    Input,
    Node,
    ParticleState,
    au,
    derived,
};
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
    ProductState,
};
use hilbert_space::faer::Mat;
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
    SpinMagLike,
    SpinPair,
    get_spin_basis,
    get_spin_pair_basis,
    get_spin_pair_magnitudes,
    spin,
};
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::MagneticField;

use crate::atom_operators::AtomParamsInputs;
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

/// The eigenstates of a separated atom in a magnetic field, in the order of their levels.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomEigenstates {
    /// The number of the level and the labels `f`, `m_f` of every state, see [`atom_eigenstates`].
    pub names: Vec<ParticleState>,
    pub energies: Vec<f64>,
    /// The coefficients of the states in the products [`atom_products`], a state in every column.
    pub vectors: Mat<f64>,
}

/// Returns the products `|s m_s⟩|i m_i⟩` of the spins of the atom `recipe`, as pairs
/// `(|s m_s⟩, |i m_i⟩)`, in ascending order of `m_f = m_s + m_i`, then of `m_s`.
pub fn atom_products(recipe: &AtomRecipe) -> Vec<(Spin, Spin)> {
    let (atom, basis) = uncoupled_basis(recipe);

    basis.elements().map(|x| (x[atom.s], x[atom.i])).collect()
}

/// Returns the atom `recipe` in uncoupled states and the basis of all of them, blocked by `m_f`.
fn uncoupled_basis(recipe: &AtomRecipe) -> (UncoupledAtom, Basis<HalfI32>) {
    let mut space = FactorSpace::new();
    let atom = UncoupledAtom::push(&mut space, recipe);
    let basis = Arc::new(space).select(|_| true, |x| atom.projection(x));

    (atom, basis)
}

/// Returns all eigenstates of the atom `recipe` with the Hamiltonian given by `factors`, in the
/// order of their levels ([`numbered_states`]).
///
/// The Hamiltonian is diagonalised in the products `|s m_s⟩|i m_i⟩`, separately for every `m_f`. A
/// state is labelled by `m_f` and by the `f` of the field-free state it correlates with: the states
/// of one `m_f` have the order of the hyperfine levels, ascending in `f` if `a_hifi ≥ 0` and
/// descending if `a_hifi < 0`. The label follows the state as the field changes, because for
/// `a_hifi ≠ 0` the block of `m_f` is tridiagonal in `m_s` with nonzero couplings, so its levels do
/// not cross.
///
/// Without a field the states are `|(s i) f m_f⟩` with the phases of the Clebsch–Gordan
/// coefficients, also for `a_hifi = 0`, where all states of one `m_f` have the same energy. In a
/// field the sign of a state is fixed by making its largest coefficient in the states
/// `|(s i) f m_f⟩` positive.
///
/// # Panics
///
/// Panics if the eigendecomposition of the Hamiltonian fails.
pub fn atom_eigenstates(recipe: &AtomRecipe, factors: AtomFactors) -> AtomEigenstates {
    // the Hamiltonian in the products |s m_s⟩|i m_i⟩, in blocks of m_f
    let (atom, basis) = uncoupled_basis(recipe);
    let hamiltonian = factors.hifi * atom.hifi() + factors.zeeman_e * atom.zeeman_e() + factors.zeeman_n * atom.zeeman_n();

    // its eigenstates, for every m_f in ascending energy, and their coefficients in the products
    let eigenstates = basis.eigenstates(&hamiltonian);
    let identity = factor_diag_mel!([atom.s], |[_s]| 1.0);
    let vectors = identity.assemble_between(&basis, &eigenstates.basis);

    // the field-free states |(s i) f m_f⟩ in the same order: every eigenstate has the f, m_f of the
    // field-free state with its index
    let mut field_free = get_spin_pair_basis(get_spin_pair_magnitudes([recipe.s], [recipe.i]));
    field_free.sort_by_key(|x| {
        let double_f = x.s().double_value() as i32;
        (x.m(), if factors.hifi < 0.0 { -double_f } else { double_f })
    });
    let named: Vec<ParticleEigenstate> = (field_free.iter().zip(&eigenstates.energies))
        .map(|(x, &energy)| ParticleEigenstate {
            energy,
            projection: x.m(),
            labels: vec![HalfI32::from_doubled(x.s().double_value() as i32), x.m()],
        })
        .collect();

    // the signs that the diagonalisation leaves open and, if all states of one m_f have the energy
    // −zeeman_e m_f, also their combinations are those of the field-free states
    let field_free_vectors = clebsch_gordan_matrix(&atom_products(recipe), &field_free);
    let is_degenerate = factors.hifi == 0.0 && factors.zeeman_e == factors.zeeman_n;
    let vectors = if is_degenerate {
        field_free_vectors
    } else {
        with_signs_of(vectors, &field_free_vectors)
    };

    // the states in the order of their levels
    let names = numbered_states(named.clone());
    let columns: Vec<usize> = (names.iter())
        .map(|name| (named.iter().position(|x| x.labels == name.labels)).expect("the numbered states are the eigenstates"))
        .collect();

    AtomEigenstates {
        energies: columns.iter().map(|&k| eigenstates.energies[k]).collect(),
        vectors: Mat::from_fn(vectors.nrows(), columns.len(), |row, column| vectors[(row, columns[column])]),
        names,
    }
}

/// Returns the node of the eigenstates of the separated atom `recipe` with parameters `params`.
pub fn atom_eigenstates_node(
    graph: &mut GraphBuilder,
    recipe: Node<AtomRecipe>,
    params: AtomParamsInputs,
    b_field: Input<Scalar<MagneticField>>,
) -> Node<AtomEigenstates> {
    let AtomParamsInputs { a_hifi, g_e, g_n } = params;

    derived!(graph, no_eq, |recipe, a_hifi, g_e, g_n, b_field| {
        let b_field = au(&b_field);
        let factors = AtomFactors {
            hifi: au(&a_hifi),
            zeeman_e: b_field * au(&g_e),
            zeeman_n: b_field * au(&g_n),
        };

        atom_eigenstates(&recipe, factors)
    })
}

/// Returns the Clebsch–Gordan coefficients `⟨s m_s i m_i|f m_f⟩` with `products` as rows and the
/// states `|(s i) f m_f⟩` as columns.
fn clebsch_gordan_matrix(products: &[(Spin, Spin)], states: &[TwiceSpin]) -> Mat<f64> {
    Mat::from_fn(products.len(), states.len(), |row, column| {
        let ((s, i), f) = (products[row], states[column]);
        if s.m + i.m == f.m() {
            clebsch_gordan_coef(s, i, f)
        } else {
            0.0
        }
    })
}

/// Returns `vectors` with the sign of each column that makes its largest coefficient in the
/// orthonormal columns of `reference` positive.
fn with_signs_of(vectors: Mat<f64>, reference: &Mat<f64>) -> Mat<f64> {
    let coefficients = reference.transpose() * &vectors;
    let signs: Vec<f64> = (coefficients.col_iter())
        .map(|column| {
            let largest = column.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()));

            largest.expect("an atom has at least one state").signum()
        })
        .collect();

    Mat::from_fn(vectors.nrows(), vectors.ncols(), |i, k| signs[k] * vectors[(i, k)])
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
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
    /// one, with a field, where the levels of one `m_f` differ, and without or for equal g-factors,
    /// where all are equal.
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
            for (zeeman_e, zeeman_n) in [(0.0, 0.0), (1e-3, 1e-3), (-2.0, 0.0), (-2.0, 1e-3)] {
                let [states, limit] = [0.0, 1e-9].map(|hifi| {
                    atom_eigenstates(
                        &recipe,
                        AtomFactors {
                            hifi,
                            zeeman_e,
                            zeeman_n,
                        },
                    )
                });

                assert_eq!(states.names.len(), limit.names.len());
                for (name, a) in states.names.iter().zip(states.vectors.col_iter()) {
                    let column = limit.names.iter().position(|x| x.labels == name.labels);
                    let b = limit.vectors.col(column.expect("the limit has the same labels"));

                    let sign = (a.transpose() * b).signum();
                    assert!(
                        (a - sign * b).norm_max() < 1e-8,
                        "s = {s}, i = {i}, B g_e = {zeeman_e}: {a:?} != {b:?}"
                    );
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

    fn labels(name: &ParticleState) -> [HalfI32; 2] {
        name.labels[..].try_into().expect("an atom has two labels")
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
                assert_eq!(states.names.len(), 6);

                let splitting = hifi * (i + 0.5);
                let x = (zeeman_n - zeeman_e) / splitting;
                for (name, &energy) in states.names.iter().zip(&states.energies) {
                    let [f, m] = labels(name).map(|x| x.value());
                    let root = if m.abs() == i + 0.5 {
                        1.0 + m.signum() * x
                    } else {
                        (1.0 + 4.0 * m * x / (2.0 * i + 1.0) + x * x).sqrt()
                    };
                    let sign = if f > i { 1.0 } else { -1.0 };
                    let expected = -splitting / (2.0 * (2.0 * i + 1.0)) - zeeman_n * m + sign * splitting / 2.0 * root;

                    assert_approx_eq!(energy, expected, 1e-13, "a = {hifi}, B = {b_field}, f = {f}, m = {m}");
                }
            }
        }
    }

    /// The vectors are orthonormal and satisfy `H v = E v` with the Hamiltonian of
    /// [`UncoupledAtom`], also for `s > 1/2`; levels are numbered in ascending energy.
    #[test]
    fn test_eigenstates_uncoupled() {
        let recipe = AtomRecipe {
            s: hu32!(3 / 2),
            ..recipe()
        };
        let mut space = FactorSpace::new();
        let atom = UncoupledAtom::push(&mut space, &recipe);
        let basis = Arc::new(space).select(|_| true, |x| atom.projection(x));
        let products: Vec<_> = basis.elements().map(|x| (x[atom.s], x[atom.i])).collect();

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

            let vectors = &states.vectors;
            let energies = Mat::from_fn(16, 16, |i, j| if i == j { states.energies[i] } else { 0.0 });

            assert_eq!(atom_products(&recipe), products);
            assert!((vectors.transpose() * vectors - Mat::<f64>::identity(16, 16)).norm_max() < 1e-14);
            assert!((&hamiltonian * vectors - vectors * energies).norm_max() < 1e-13);
            assert!(states.energies.is_sorted());
            assert!((0..).zip(&states.names).all(|(level, x)| x.level == level));
        }
    }

    /// Without a field the vectors are Clebsch–Gordan coefficients, also without the hyperfine
    /// coupling, and degenerate levels are numbered by `m_f`.
    #[test]
    fn test_zero_field() {
        for (hifi, f_order) in [(1.5, [1, 2]), (-1.5, [2, 1])] {
            let states = atom_eigenstates(&recipe(), field_free(hifi));
            let ordered: Vec<_> = states.names.iter().map(labels).collect();
            let expected: Vec<_> = (f_order.into_iter())
                .flat_map(|f| (-f..=f).map(move |m| [f, m].map(HalfI32::from)))
                .collect();
            assert_eq!(ordered, expected);
        }

        for hifi in [1.5, 0.0, -1.5] {
            let states = atom_eigenstates(&recipe(), field_free(hifi));
            for (name, vector) in states.names.iter().zip(states.vectors.col_iter()) {
                let [f, m] = labels(name);
                let f = spin!(HalfU32::from_doubled(f.double_value() as u32), m);
                for (&(m_s, m_i), &coefficient) in atom_products(&recipe()).iter().zip(vector.iter()) {
                    let expected = if m_s.m + m_i.m == m {
                        clebsch_gordan_coef(m_s, m_i, f)
                    } else {
                        0.0
                    };
                    assert_approx_eq!(coefficient, expected, 1e-14, "a = {hifi}, f = {f:?}");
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
