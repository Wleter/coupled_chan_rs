//! Coupling of two angular momenta.
//!
//! [`coupling`] combines the uncoupled states `|j1 m1⟩|j2 m2⟩` of a basis to the coupled states
//! `|(j1 j2) J M⟩`, usually used as one factor of a space ([`FactorSpace::replaced`],
//! [`FactorSpace::push_basis`]). More angular momenta are coupled level by level: a factor of
//! coupled states is one of the angular momenta of the next level.
//!
//! [`FactorSpace::replaced`]: hilbert_space::factor_space::FactorSpace::replaced
//! [`FactorSpace::push_basis`]: hilbert_space::factor_space::FactorSpace::push_basis

use std::collections::HashMap;

use clebsch_gordan::half_integer::HalfI32;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
};

use crate::ops::clebsch_gordan_coef;
use crate::{
    Multiplet,
    SpinPair,
    get_summed_spin_basis,
};

/// The label of a state `|(j1 j2) J M⟩` coupled from states with the labels `A` and `B`.
pub type CoupledLabel<A, B> = SpinPair<<A as Multiplet>::Magnitude, <B as Multiplet>::Magnitude>;

/// Returns the coupled states `|(j1 j2) J M⟩` made of the states of `uncoupled`, a basis of product
/// states `|j1 m1⟩|j2 m2⟩` of the factors `first` and `second`, and their labels.
///
/// The label of a coupled state is the [`SpinPair`] of the magnitudes of `j1`, `j2` and of
/// `|J M⟩`, so coupled states of different `(j1, j2)` stay distinct. They are ordered by
/// `(j1, j2)` in the order of first appearance in the basis, then by `J`, then by `M`; only the
/// `M` occurring in the basis are kept.
///
/// The basis must contain, for every `(j1, j2, M)` it has, all uncoupled states with
/// `m1 + m2 = M`. This holds for a basis selected by the magnitudes and the total projection, but
/// not e.g. by `m1` alone. The space of the basis has no other factors, on which the coupled states
/// would depend.
///
/// # Panics
///
/// Panics if `first` or `second` is not a factor of the space of `uncoupled`, its states are
/// combinations of product states, or it lacks an uncoupled state (the coupled states are then not
/// orthonormal, see [`Basis::combined`]).
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use hilbert_space::factor_space::FactorSpace;
/// use spin_algebra::coupling::coupling;
/// use spin_algebra::{
///     get_spin_basis,
///     hi32,
///     hu32,
///     spin,
/// };
///
/// let half = hu32!(1 / 2);
/// let mut space = FactorSpace::new();
/// let s = space.push_factor(get_spin_basis(half));
/// let i = space.push_factor(get_spin_basis(half));
/// let l = space.push_factor(vec![0, 1, 2]);
///
/// let spins = Arc::new(space.subspace([s.erase(), i.erase()])).select_unblocked(|_| true);
/// let (coupled, labels) = coupling(&spins, s, i);
/// assert_eq!(labels[0], spin!((half, half), hu32!(0), hi32!(0)));
///
/// // the coupled spins as one factor, next to `l`
/// let (space, f) = space.replaced(&coupled, labels);
/// let basis = Arc::new(space).select_unblocked(|x| x[f].spin.s == hu32!(1) && x[l] == 0);
/// assert_eq!(basis.len(), 3);
/// ```
pub fn coupling<K, A: Multiplet, B: Multiplet>(
    uncoupled: &Basis<K>,
    first: FactorId<A>,
    second: FactorId<B>,
) -> (Basis<()>, Vec<CoupledLabel<A, B>>) {
    let states: Vec<(A, B)> = uncoupled.elements().map(|x| (x[first], x[second])).collect();

    // the uncoupled states of every (j1, j2) and total projection M
    let mut magnitudes = Vec::new();
    let mut by_projection: HashMap<(A::Magnitude, B::Magnitude, HalfI32), Vec<usize>> = HashMap::new();
    for (index, (a, b)) in states.iter().enumerate() {
        let (j1, j2) = (a.magnitude(), b.magnitude());
        if !magnitudes.contains(&(j1, j2)) {
            magnitudes.push((j1, j2));
        }

        by_projection.entry((j1, j2, a.m() + b.m())).or_default().push(index);
    }

    let mut labels = Vec::new();
    let mut coupled = Vec::new();
    for (j1, j2) in magnitudes {
        for spin in get_summed_spin_basis(j1, j2) {
            let Some(indices) = by_projection.get(&(j1, j2, spin.m)) else {
                continue;
            };

            let terms = (indices.iter())
                .map(|&index| {
                    let (a, b) = states[index];
                    (index, clebsch_gordan_coef(a, b, spin))
                })
                .collect();

            labels.push(SpinPair::new((j1, j2), spin));
            coupled.push(((), terms));
        }
    }

    (uncoupled.combined(coupled), labels)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use clebsch_gordan::half_integer::HalfU32;
    use clebsch_gordan::{
        hi32,
        hu32,
    };
    use hilbert_space::factor_mel;
    use hilbert_space::factor_operator::FactorOperator;
    use hilbert_space::factor_space::FactorSpace;

    use super::*;
    use crate::ops::dot;
    use crate::{
        Spin,
        SpinLike,
        SpinMagLike,
        get_spin_basis,
        spin,
    };

    /// The basis of uncoupled states `|s m_s⟩|i m_i⟩` for which `filter(m_s, m_i)` is true, and
    /// the handles of `s` and `i`.
    fn uncoupled(
        s: HalfU32,
        i: HalfU32,
        mut filter: impl FnMut(HalfI32, HalfI32) -> bool,
    ) -> (Basis<()>, FactorId<Spin>, FactorId<Spin>) {
        let mut space = FactorSpace::new();
        let s = space.push_factor(get_spin_basis(s));
        let i = space.push_factor(get_spin_basis(i));
        let basis = Arc::new(space).select_unblocked(|x| filter(x[s].m, x[i].m));

        (basis, s, i)
    }

    fn s_dot_i(s: FactorId<Spin>, i: FactorId<Spin>) -> FactorOperator {
        factor_mel!([s, i], |[s, i]| dot(s, i))
    }

    /// Asserts that `operator` is diagonal in `basis` with the elements `expected`.
    fn assert_diagonal_in(basis: &Basis<()>, operator: &FactorOperator, expected: &[f64]) {
        let matrix = operator.assemble(basis);

        assert_eq!(matrix.nrows(), expected.len());
        for i in 0..expected.len() {
            for j in 0..expected.len() {
                let element = if i == j { expected[i] } else { 0.0 };
                assert!(
                    (matrix[(i, j)] - element).abs() <= 1e-14,
                    "element ({i}, {j}) is {}, expected {element}",
                    matrix[(i, j)]
                );
            }
        }
    }

    #[test]
    fn test_two_spins_half() {
        let half = hu32!(1 / 2);
        let (basis, s, i) = uncoupled(half, half, |_, _| true);
        let (coupled, labels) = coupling(&basis, s, i);
        assert_eq!(
            labels,
            [
                spin!((half, half), hu32!(0), hi32!(0)),
                spin!((half, half), hu32!(1), hi32!(-1)),
                spin!((half, half), hu32!(1), hi32!(0)),
                spin!((half, half), hu32!(1), hi32!(1)),
            ]
        );

        // uncoupled states (m_s, m_i), s fastest: (-, -), (+, -), (-, +), (+, +)
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let expected = [
            [0.0, 1.0, 0.0, 0.0],
            [r, 0.0, r, 0.0],
            [-r, 0.0, r, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for (row, expected_row) in expected.iter().enumerate() {
            let state = basis.element(row).indices();
            for (col, &element) in expected_row.iter().enumerate() {
                let coefs = coupled.terms(col).filter(|(x, _)| x.indices() == state).map(|x| x.1);
                let coef: f64 = coefs.sum();
                assert!((coef - element).abs() <= 1e-15, "U[({row}, {col})] = {coef}");
            }
        }

        // s·i = (S² - s² - i²) / 2: -3/4 in the singlet, 1/4 in the triplet
        assert_diagonal_in(&coupled, &s_dot_i(s, i), &[-0.75, 0.25, 0.25, 0.25]);
    }

    #[test]
    fn test_fixed_total_projection() {
        let (basis, s, i) = uncoupled(hu32!(1), hu32!(1), |m_s, m_i| m_s + m_i == hi32!(0));

        let (coupled, labels) = coupling(&basis, s, i);
        let totals: Vec<(HalfU32, HalfI32)> = labels.iter().map(|f| (f.s(), f.m())).collect();
        assert_eq!(totals, [(hu32!(0), hi32!(0)), (hu32!(1), hi32!(0)), (hu32!(2), hi32!(0))]);

        // s·i = (J (J + 1) - 4) / 2
        assert_diagonal_in(&coupled, &s_dot_i(s, i), &[-2.0, -1.0, 1.0]);
    }

    #[test]
    fn test_coupled_multiplets() {
        // two atoms with spins 1/2 coupled to f1 and f2, then (f1 f2) F
        let half = hu32!(1 / 2);
        let (atom_1, s1, i1) = uncoupled(half, half, |_, _| true);
        let (atom_2, s2, i2) = uncoupled(half, half, |_, _| true);

        let (coupled_1, labels_1) = coupling(&atom_1, s1, i1);
        let (coupled_2, labels_2) = coupling(&atom_2, s2, i2);
        let mut atoms = FactorSpace::new();
        let f1 = atoms.push_basis(&coupled_1, labels_1);
        let f2 = atoms.push_basis(&coupled_2, labels_2);

        let (coupled, labels) = coupling(&Arc::new(atoms).select_unblocked(|_| true), f1, f2);

        // (f1, f2) in order of first appearance (f1 fastest), then F ascending
        let mut multiplets: Vec<(HalfU32, HalfU32, HalfU32)> = vec![];
        for label in &labels {
            let multiplet = (label.pair.0.s(), label.pair.1.s(), label.s());
            if !multiplets.contains(&multiplet) {
                multiplets.push(multiplet);
            }
        }
        let (zero, one, two) = (hu32!(0), hu32!(1), hu32!(2));
        assert_eq!(
            multiplets,
            [
                (zero, zero, zero),
                (one, zero, one),
                (zero, one, one),
                (one, one, zero),
                (one, one, one),
                (one, one, two),
            ]
        );
        assert_eq!(labels.len(), 16);

        // s1·i1 is diagonal in f1 through all levels
        let expected: Vec<f64> = (labels.iter())
            .map(|label| if label.pair.0.s() == zero { -0.75 } else { 0.25 })
            .collect();
        assert_diagonal_in(&coupled, &s_dot_i(s1, i1), &expected);
    }

    #[test]
    #[should_panic(expected = "state 0 with squared norm")]
    fn test_incomplete_basis() {
        // only m_s = 1/2: the singlet lacks |-1/2, 1/2⟩
        let half = hu32!(1 / 2);
        let (basis, s, i) = uncoupled(half, half, |m_s, _| m_s == hi32!(1 / 2));

        coupling(&basis, s, i);
    }
}
