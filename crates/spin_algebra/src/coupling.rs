//! Angular momentum coupling of a factor made of a basis of two angular momenta.
//!
//! [`coupling`] gives the sparse [`FactorTransform`] from the uncoupled states `|j1 m1⟩|j2 m2⟩` of
//! such a factor (see [`FactorSpace::push_basis`]) to the coupled states `|(j1 j2) J M⟩`. More
//! angular momenta are coupled level by level: a basis of the coupled space becomes a factor of
//! the next level.

use std::collections::HashMap;

use clebsch_gordan::half_integer::HalfI32;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    InnerState,
};
use hilbert_space::factor_transform::FactorTransform;
use hilbert_space::product_transform::TransformedState;

use crate::ops::clebsch_gordan_coef;
use crate::{
    Multiplet,
    SpinPair,
    get_summed_spin_basis,
};

/// Returns the transform of `pair` to the coupled states `|(j1 j2) J M⟩`, where `pair` is a factor
/// of `space` made of a basis of uncoupled states `|j1 m1⟩|j2 m2⟩`, with the labels of factors
/// `first` and `second` of its inner space.
///
/// The label of a coupled state is the [`SpinPair`] of the magnitudes of `j1`, `j2` and of
/// `|J M⟩`, so coupled states of different `(j1, j2)` stay distinct. They are ordered by
/// `(j1, j2)` in the order of first appearance in the basis, then by `J`, then by `M`; only the
/// `M` occurring in the basis are kept.
///
/// The basis must contain, for every `(j1, j2, M)` it has, all uncoupled states with
/// `m1 + m2 = M`. This holds for a basis selected by the magnitudes and the total projection, but
/// not e.g. by `m1` alone.
///
/// # Panics
///
/// Panics if `pair` is not a factor of `space`, `first` or `second` is not a factor of its inner
/// space, or the basis lacks an uncoupled state (the coupled states are then not orthonormal, see
/// [`FactorTransform::sparse`]).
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
/// let mut atom = FactorSpace::new();
/// let s = atom.push_factor(get_spin_basis(hu32!(1 / 2)));
/// let i = atom.push_factor(get_spin_basis(hu32!(1 / 2)));
/// let uncoupled = Arc::new(atom).select_unblocked(|_| true);
///
/// let mut space = FactorSpace::new();
/// let pair = space.push_basis(&uncoupled);
///
/// let transform = coupling(&space, pair, s, i);
/// let (coupled, f) = space.transformed(&transform);
///
/// let half = hu32!(1 / 2);
/// assert_eq!(
///     transform.labels()[0],
///     spin!((half, half), hu32!(0), hi32!(0))
/// );
/// assert_eq!(coupled.factor_labels(f).len(), 4);
/// ```
pub fn coupling<A: Multiplet, B: Multiplet>(
    space: &FactorSpace,
    pair: FactorId<InnerState>,
    first: FactorId<A>,
    second: FactorId<B>,
) -> FactorTransform<SpinPair<A::Magnitude, B::Magnitude>> {
    let uncoupled: Vec<(A, B)> = space.factor_labels(pair).map(|state| (state[first], state[second])).collect();

    // the uncoupled states of every (j1, j2) and total projection M
    let mut magnitudes = Vec::new();
    let mut by_projection: HashMap<(A::Magnitude, B::Magnitude, HalfI32), Vec<usize>> = HashMap::new();
    for (index, (a, b)) in uncoupled.iter().enumerate() {
        let (j1, j2) = (a.magnitude(), b.magnitude());
        if !magnitudes.contains(&(j1, j2)) {
            magnitudes.push((j1, j2));
        }

        by_projection.entry((j1, j2, a.m() + b.m())).or_default().push(index);
    }

    let mut coupled = Vec::new();
    for (j1, j2) in magnitudes {
        for spin in get_summed_spin_basis(j1, j2) {
            let Some(indices) = by_projection.get(&(j1, j2, spin.m)) else {
                continue;
            };

            let terms = (indices.iter())
                .map(|&index| {
                    let (a, b) = uncoupled[index];
                    (index, clebsch_gordan_coef(a, b, spin))
                })
                .collect();

            coupled.push(TransformedState::new(SpinPair::new((j1, j2), spin), terms));
        }
    }

    FactorTransform::sparse(space, pair, coupled)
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
    use hilbert_space::factor_space::Basis;
    use hilbert_space::space::DynSubspaceElement;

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

    /// The space with `basis` as its only factor, and the handle of that factor.
    fn space_of<K>(basis: &Basis<K>) -> (Arc<FactorSpace>, FactorId<InnerState>) {
        let mut space = FactorSpace::new();
        let pair = space.push_basis(basis);

        (Arc::new(space), pair)
    }

    fn s_dot_i(s: FactorId<Spin>, i: FactorId<Spin>) -> FactorOperator {
        factor_mel!([s, i], |[s, i]| dot(s, i))
    }

    /// Asserts that `operator` on `space` is diagonal with elements `expected` in the states of
    /// `transform`.
    fn assert_diagonal_in<L: DynSubspaceElement + Clone>(
        space: &Arc<FactorSpace>,
        operator: &FactorOperator,
        transform: &FactorTransform<L>,
        expected: &[f64],
    ) {
        let (coupled, _) = space.transformed(transform);
        let matrix = operator
            .transformed(space, transform)
            .assemble(&Arc::new(coupled).select_unblocked(|_| true));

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
        let (space, pair) = space_of(&basis);

        let transform = coupling(&space, pair, s, i);
        assert_eq!(
            transform.labels(),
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
        let u = transform.to_matrix();
        for (row, expected_row) in expected.iter().enumerate() {
            for (col, &element) in expected_row.iter().enumerate() {
                assert!(
                    (u[(row, col)] - element).abs() <= 1e-15,
                    "U[({row}, {col})] = {}",
                    u[(row, col)]
                );
            }
        }

        // s·i = (S² - s² - i²) / 2: -3/4 in the singlet, 1/4 in the triplet
        let operator = s_dot_i(s, i).lifted(&space, pair);
        assert_diagonal_in(&space, &operator, &transform, &[-0.75, 0.25, 0.25, 0.25]);
    }

    #[test]
    fn test_fixed_total_projection() {
        let (basis, s, i) = uncoupled(hu32!(1), hu32!(1), |m_s, m_i| m_s + m_i == hi32!(0));
        let (space, pair) = space_of(&basis);

        let transform = coupling(&space, pair, s, i);
        let totals: Vec<(HalfU32, HalfI32)> = transform.labels().iter().map(|f| (f.s(), f.m())).collect();
        assert_eq!(totals, [(hu32!(0), hi32!(0)), (hu32!(1), hi32!(0)), (hu32!(2), hi32!(0))]);

        // s·i = (J (J + 1) - 4) / 2
        let operator = s_dot_i(s, i).lifted(&space, pair);
        assert_diagonal_in(&space, &operator, &transform, &[-2.0, -1.0, 1.0]);
    }

    #[test]
    fn test_coupled_multiplets() {
        // two atoms with spins 1/2 coupled to f1 and f2, then (f1 f2) F
        let half = hu32!(1 / 2);
        let (atom_1, s1, i1) = uncoupled(half, half, |_, _| true);
        let (atom_2, s2, i2) = uncoupled(half, half, |_, _| true);

        let mut atoms = FactorSpace::new();
        let a1 = atoms.push_basis(&atom_1);
        let a2 = atoms.push_basis(&atom_2);
        let atoms = Arc::new(atoms);

        let c1 = coupling(&atoms, a1, s1, i1);
        let (atoms_1, f1) = atoms.transformed(&c1);
        let c2 = coupling(&atoms_1, a2, s2, i2);
        let (atoms_2, f2) = atoms_1.transformed(&c2);

        let (space, pair) = space_of(&Arc::new(atoms_2).select_unblocked(|_| true));
        let transform = coupling(&space, pair, f1, f2);

        // (f1, f2) in order of first appearance (f1 fastest), then F ascending
        let mut multiplets: Vec<(HalfU32, HalfU32, HalfU32)> = vec![];
        for label in transform.labels() {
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
        assert_eq!(transform.labels().len(), 16);

        // s1·i1 is diagonal in f1 through all levels
        let operator = s_dot_i(s1, i1)
            .lifted(&atoms, a1)
            .transformed(&atoms, &c1)
            .lifted(&space, pair);
        let expected: Vec<f64> = (transform.labels().iter())
            .map(|label| if label.pair.0.s() == zero { -0.75 } else { 0.25 })
            .collect();
        assert_diagonal_in(&space, &operator, &transform, &expected);
    }

    #[test]
    #[should_panic(expected = "transform state 0 with squared norm")]
    fn test_incomplete_basis() {
        // only m_s = 1/2: the singlet lacks |-1/2, 1/2⟩
        let half = hu32!(1 / 2);
        let (basis, s, i) = uncoupled(half, half, |m_s, _| m_s == hi32!(1 / 2));
        let (space, pair) = space_of(&basis);

        coupling(&space, pair, s, i);
    }
}
