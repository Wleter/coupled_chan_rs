//! Bases of combinations of the states of another [`Basis`], e.g. exchange-symmetrised states of
//! identical particles.
//!
//! [`Basis::combined`] takes the terms of the new states, [`Basis::symmetrised`] forms the states
//! of definite symmetry under an exchange. The result is a [`Basis`] of the same space, in which
//! operators are assembled as in any other: with the new states as columns of `U`, the matrix of
//! an operator with the matrix `O` in the product states is `Uᵀ O U`.
//!
//! The caller gives the block key of every new state. To keep a single symmetry (e.g. only
//! symmetric states of identical bosons), leave out the other states; to keep all of them
//! separated, make the symmetry part of the key.

use std::collections::{
    BTreeMap,
    HashMap,
};
use std::sync::Arc;

use crate::factor_space::{
    Basis,
    Combination,
    ProductState,
};

/// Largest deviation of the overlaps of new states given by their terms from `δ_kl`: far above
/// rounding errors of coefficients from closed forms (e.g. Clebsch–Gordan coefficients), far below
/// any deliberate non-orthogonality.
const ORTHONORMAL_TOLERANCE: f64 = 1e-12;

impl<K> Basis<K> {
    /// Returns the basis of the orthonormal combinations `Σ c |i⟩` of the states `|i⟩` of this
    /// basis, given as pairs of the block key of the new state and its terms `(i, c)`.
    ///
    /// Blocks are ordered by key; states within a block keep the order they are given in.
    ///
    /// # Panics
    ///
    /// Panics if a state has no terms, a term refers to a state outside this basis, or the new
    /// states are not orthonormal up to `1e-12`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f64::consts::FRAC_1_SQRT_2;
    /// use std::sync::Arc;
    ///
    /// use hilbert_space::factor_mel;
    /// use hilbert_space::factor_space::FactorSpace;
    ///
    /// let mut space = FactorSpace::new();
    /// let spin = space.push_factor(vec![-1, 1]);
    /// let basis = Arc::new(space).select_unblocked(|_| true);
    ///
    /// // the eigenstates of the spin flip, blocked by their eigenvalues
    /// let states = [-1, 1].map(|sign| {
    ///     (
    ///         sign,
    ///         vec![(0, FRAC_1_SQRT_2), (1, sign as f64 * FRAC_1_SQRT_2)],
    ///     )
    /// });
    /// let eigenstates = basis.combined(states);
    ///
    /// let flip = factor_mel!([spin], |[s]| if s.bra != s.ket { 1.0 } else { 0.0 });
    /// let matrix = flip.assemble(&eigenstates);
    ///
    /// assert!((matrix[(0, 0)] + 1.0).abs() < 1e-15);
    /// assert!((matrix[(1, 1)] - 1.0).abs() < 1e-15);
    /// assert_eq!(matrix[(0, 1)], 0.0);
    /// ```
    pub fn combined<K2: Ord>(&self, states: impl IntoIterator<Item = (K2, Vec<(usize, f64)>)>) -> Basis<K2> {
        let (elements, _) = self.parts();

        let mut keys = vec![];
        let mut columns: Vec<Combination> = vec![];
        for (key, terms) in states {
            assert!(!terms.is_empty(), "combined state without terms");
            assert!(
                terms.iter().all(|&(i, _)| i < self.len()),
                "combined state with a term outside the basis of {} states",
                self.len()
            );

            keys.push(key);
            columns.push(self.in_product_states(terms));
        }
        assert_orthonormal(elements.len(), &columns);

        let mut grouped: BTreeMap<K2, Vec<Combination>> = BTreeMap::new();
        for (key, column) in keys.into_iter().zip(columns) {
            grouped.entry(key).or_default().push(column);
        }

        Basis::of_combinations(Arc::clone(self.space()), elements.to_vec(), grouped)
    }

    /// Returns the basis of the states of definite symmetry under the exchange
    /// `P|x⟩ = φ(x) |x'⟩`, where `exchange(x)` gives the partner `x'` of the product state `x`, as
    /// its factor indices ([`ProductState::indices`], [`ProductState::swapped`]), and the phase
    /// `φ(x)`.
    ///
    /// For every pair of partners `x ≠ x'` (in order of the first one in this basis) the states
    /// are `(|x⟩ + σ φ(x) |x'⟩) / √2` with the symmetry `σ = 1`, then `σ = -1`; a state that is its
    /// own partner is itself of symmetry `σ = φ(x)`.
    ///
    /// `key(block, σ)` gives the block key of a state of symmetry `σ` made of states of the block
    /// with the key `block`, or `None` to leave the state out.
    ///
    /// E.g. for identical bosons `a`, `b` with a partial wave `l` in a basis blocked by `l`,
    /// `exchange` returns `x.swapped([(a.erase(), b.erase())])` with the phase `(-1)^l`, and `key`
    /// is `|&l, sign| (sign == 1).then_some(l)`.
    ///
    /// # Panics
    ///
    /// Panics if this basis is not one of product states, a partner is not in the same block of
    /// it, or `exchange` is not an involution: the partner of `x'` is not `x`, or
    /// `φ(x) φ(x') ≠ 1`.
    pub fn symmetrised<K2: Ord>(
        &self,
        mut exchange: impl FnMut(ProductState) -> (Vec<usize>, f64),
        mut key: impl FnMut(&K, i32) -> Option<K2>,
    ) -> Basis<K2> {
        let positions: HashMap<&[usize], usize> = self.elements().enumerate().map(|(i, x)| (x.indices(), i)).collect();
        let mut partner = |i| {
            let (indices, phase) = exchange(self.element(i));
            let position = *positions.get(&*indices).expect("exchange partner outside the basis");

            (position, phase)
        };

        let mut grouped: BTreeMap<K2, Vec<Combination>> = BTreeMap::new();
        for block in self.blocks() {
            let mut push = |sign, terms| {
                if let Some(key) = key(block.key(), sign) {
                    grouped.entry(key).or_default().push(terms);
                }
            };

            for i in block.range() {
                let (j, phase) = partner(i);
                let (back, back_phase) = partner(j);
                assert!(
                    back == i && (phase * back_phase - 1.0).abs() < 1e-12,
                    "exchange is not an involution"
                );
                assert!(block.range().contains(&j), "exchange partner in another block");

                if j == i {
                    push(phase.round() as i32, vec![(i, 1.0)]);
                } else if j > i {
                    let c = std::f64::consts::FRAC_1_SQRT_2;
                    for sign in [1, -1] {
                        push(sign, vec![(i, c), (j, sign as f64 * phase * c)]);
                    }
                }
            }
        }

        let (elements, _) = self.parts();
        Basis::of_combinations(Arc::clone(self.space()), elements.to_vec(), grouped)
    }
}

/// Asserts that the sparse `columns` of a matrix with `rows` rows are orthonormal up to
/// [`ORTHONORMAL_TOLERANCE`], computing only the overlaps of columns with a common row.
fn assert_orthonormal(rows: usize, columns: &[Vec<(usize, f64)>]) {
    // the (column, summed coefficient) pairs of every row, in column order
    let mut row_terms: Vec<Vec<(usize, f64)>> = vec![vec![]; rows];
    for (k, column) in columns.iter().enumerate() {
        for &(i, coef) in column {
            match row_terms[i].last_mut() {
                Some((last, sum)) if *last == k => *sum += coef,
                _ => row_terms[i].push((k, coef)),
            }
        }
    }

    // overlaps (k, l) with k <= l
    let mut overlaps: HashMap<(usize, usize), f64> = HashMap::new();
    for terms in &row_terms {
        for (a, &(k, coef_k)) in terms.iter().enumerate() {
            for &(l, coef_l) in &terms[a..] {
                *overlaps.entry((k, l)).or_default() += coef_k * coef_l;
            }
        }
    }

    for k in 0..columns.len() {
        let norm = overlaps.get(&(k, k)).copied().unwrap_or(0.0);
        assert!(
            (norm - 1.0).abs() <= ORTHONORMAL_TOLERANCE,
            "state {k} with squared norm {norm}"
        );
    }
    for (&(k, l), &overlap) in &overlaps {
        assert!(
            k == l || overlap.abs() <= ORTHONORMAL_TOLERANCE,
            "states {k} and {l} with overlap {overlap}"
        );
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::factor_operator::FactorOperator;
    use crate::factor_space::{
        FactorId,
        FactorSpace,
    };
    use crate::{
        factor_diag_mel,
        factor_mel,
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Level(i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct PartialWave(i32);

    struct Pair {
        basis: Basis<i32>,
        a: FactorId<Level>,
        b: FactorId<Level>,
        l: FactorId<PartialWave>,
    }

    /// Two identical atoms with three levels and a partial wave `l ≤ 2`, all product states
    /// blocked by `l` (index `i + 3 j + 9 l`).
    fn pair() -> Pair {
        let mut space = FactorSpace::new();
        let a = space.push_factor((0..3).map(Level).collect());
        let b = space.push_factor((0..3).map(Level).collect());
        let l = space.push_factor((0..3).map(PartialWave).collect());
        let basis = Arc::new(space).select(|_| true, |x| x[l].0);

        Pair { basis, a, b, l }
    }

    /// The terms of the states of symmetry `sign` under `|i j l⟩ → (-1)^l |j i l⟩` with their
    /// `(sign, l)`, the product state with the smaller index first with a positive coefficient.
    fn exchange_states(sign: i32) -> Vec<((i32, i32), Combination)> {
        let index = |i: i32, j: i32, l: i32| (i + 3 * j + 9 * l) as usize;
        let mut states = vec![];
        for l in 0..3 {
            let phase = sign * if l % 2 == 0 { 1 } else { -1 };
            for i in 0..3 {
                for j in 0..=i {
                    if j < i {
                        let c = std::f64::consts::FRAC_1_SQRT_2;
                        states.push(((sign, l), vec![(index(i, j, l), c), (index(j, i, l), phase as f64 * c)]));
                    } else if phase == 1 {
                        states.push(((sign, l), vec![(index(i, i, l), 1.0)]));
                    }
                }
            }
        }
        states.sort_by_key(|(_, terms)| terms[0].0);

        states
    }

    /// The states of both symmetries, blocked by the symmetry.
    fn both_symmetries(pair: &Pair) -> Basis<i32> {
        let states = [exchange_states(1), exchange_states(-1)].concat();

        pair.basis
            .combined(states.into_iter().map(|((sign, _), terms)| (sign, terms)))
    }

    /// Operator symmetric under the exchange: level energies, a product coupling of the atoms,
    /// and a coupling of `l` to `l ± 2` times the sum of single-atom operators.
    fn symmetric_operator(Pair { a, b, l, .. }: &Pair) -> FactorOperator {
        let energy = |x: FactorId<Level>| factor_diag_mel!([x], |[x]| (x.0 * x.0) as f64 + 0.5);
        let single = |x: FactorId<Level>| factor_mel!([x], |[x]| (x.bra.0 + x.ket.0 + 1) as f64);
        let anisotropy = factor_mel!([*l], |[l]| if (l.bra.0 - l.ket.0).abs() == 2 { 0.3 } else { 0.0 });

        energy(*a) + energy(*b) + single(*a).tensor(&single(*b)) + anisotropy.tensor(&(single(*a) + single(*b)))
    }

    /// Operator on `a` and `l` without symmetry.
    fn generic_operator(&Pair { a, l, .. }: &Pair) -> FactorOperator {
        factor_mel!([a, l], |[a, l]| (7 * a.bra.0 - 2 * a.ket.0 + 3 * l.bra.0 * l.ket.0 + 1)
            as f64)
    }

    /// Dense `U` with the states of `basis` as columns, expanded in the product states of
    /// [`pair`].
    fn dense_combinations<K>(basis: &Basis<K>) -> Mat<f64> {
        let mut u = Mat::zeros(27, basis.len());
        for k in 0..basis.len() {
            for (x, c) in basis.terms(k) {
                u[(x.indices()[0] + 3 * x.indices()[1] + 9 * x.indices()[2], k)] += c;
            }
        }

        u
    }

    /// Asserts equality up to rounding relative to the largest element.
    fn assert_matrix_eq(actual: &Mat<f64>, expected: &Mat<f64>) {
        assert_eq!((actual.nrows(), actual.ncols()), (expected.nrows(), expected.ncols()));
        let error = (actual - expected).norm_max();
        let scale = expected.norm_max();

        assert!(error <= 1e-14 * scale, "error {error:e} for elements up to {scale:e}");
    }

    #[test]
    fn test_combined() {
        let pair = pair();
        let basis = both_symmetries(&pair);

        // 3 levels: 6 symmetric and 3 antisymmetric level pairs; (-1)^l swaps them for odd l
        assert_eq!(basis.len(), 27);
        let keys: Vec<i32> = basis.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, [-1, 1]);
        assert_eq!(basis.blocks()[0].range(), 0..3 + 6 + 3);
        assert_eq!(basis.blocks()[1].range(), 12..12 + 6 + 3 + 6);

        // states keep the given order within a block
        let expected = [exchange_states(-1), exchange_states(1)].concat();
        for (k, (_, terms)) in expected.iter().enumerate() {
            let expected = terms.iter().map(|&(i, c)| (pair.basis.element(i).indices().to_vec(), c));
            assert!(basis.terms(k).map(|(x, c)| (x.indices().to_vec(), c)).eq(expected), "k = {k}");
        }
    }

    /// Combinations of combinations are expanded in the product states: rotations by the angles
    /// `x` and `y` give the one by `x + y`.
    #[test]
    fn test_combined_twice() {
        let rotation = |angle: f64| {
            let (sin, cos) = angle.sin_cos();

            [((), vec![(0, cos), (1, sin)]), ((), vec![(0, -sin), (1, cos)])]
        };
        let pair = pair();
        let twice = pair.basis.combined(rotation(0.3)).combined(rotation(0.4));
        let expected = pair.basis.combined(rotation(0.7));

        assert_matrix_eq(&dense_combinations(&twice), &dense_combinations(&expected));
        let operator = generic_operator(&pair);
        assert_matrix_eq(&operator.assemble(&twice), &operator.assemble(&expected));
    }

    #[test]
    fn test_assemble() {
        let pair = pair();
        let basis = both_symmetries(&pair);
        let u = dense_combinations(&basis);

        // an operator without symmetry, against U^T O U
        let generic = generic_operator(&pair);
        let full = generic.assemble(&pair.basis);
        assert_matrix_eq(&generic.assemble(&basis), &(u.transpose() * &full * &u));

        // a symmetric operator does not couple the symmetries, and its blocks are the diagonal
        // blocks of the whole matrix
        let operator = symmetric_operator(&pair);
        let matrix = operator.assemble(&basis);
        let expected = u.transpose() * operator.assemble(&pair.basis) * &u;
        assert_matrix_eq(&matrix, &expected);

        let (minus, plus) = (basis.blocks()[0].len(), basis.blocks()[1].len());
        assert!(matrix.submatrix(0, minus, minus, plus).norm_max() <= 1e-14 * expected.norm_max());

        let blocks = operator.assemble_blocks(&basis);
        assert_matrix_eq(&blocks[0], &matrix.submatrix(0, 0, minus, minus).to_owned());
        assert_matrix_eq(&blocks[1], &matrix.submatrix(minus, minus, plus, plus).to_owned());
    }

    /// Between combinations and product states, on either side.
    #[test]
    fn test_assemble_between() {
        let pair = pair();
        let symmetric = pair.basis.symmetrised(exchange(&pair), |&l, sign| (sign == 1).then_some(l));
        // another basis of the same space, so the two bases index different product states
        let l_two = pair.basis.space().select_unblocked(|labels| labels[pair.l].0 == 2);
        let generic = generic_operator(&pair);
        let u = dense_combinations(&symmetric);

        let expected = u.transpose() * generic.assemble_between(&pair.basis, &l_two);
        assert_matrix_eq(&generic.assemble_between(&symmetric, &l_two), &expected);

        let expected = generic.assemble_between(&l_two, &pair.basis) * &u;
        assert_matrix_eq(&generic.assemble_between(&l_two, &symmetric), &expected);
    }

    /// Swaps the atoms with the phase `(-1)^l`.
    fn exchange(pair: &Pair) -> impl FnMut(ProductState) -> (Vec<usize>, f64) + use<> {
        let (a, b, l) = (pair.a, pair.b, pair.l);

        move |x| {
            let phase = if x[l].0 % 2 == 0 { 1.0 } else { -1.0 };

            (x.swapped([(a.erase(), b.erase())]), phase)
        }
    }

    fn assert_basis_eq<K: PartialEq + std::fmt::Debug>(actual: &Basis<K>, expected: &Basis<K>) {
        let blocks = |basis: &Basis<K>| basis.blocks().iter().map(|x| x.range()).collect::<Vec<_>>();
        assert_eq!(blocks(actual), blocks(expected));
        assert!((actual.blocks().iter().map(|x| x.key())).eq(expected.blocks().iter().map(|x| x.key())));

        let terms = |basis: &Basis<K>, k| basis.terms(k).map(|(x, c)| (x.indices().to_vec(), c)).collect::<Vec<_>>();
        for k in 0..expected.len() {
            assert_eq!(terms(actual, k), terms(expected, k), "k = {k}");
        }
    }

    #[test]
    fn test_symmetrised() {
        let pair = pair();

        // both symmetries, separated by the key
        let basis = pair.basis.symmetrised(exchange(&pair), |&l, sign| Some((sign, l)));
        let expected = pair.basis.combined([exchange_states(1), exchange_states(-1)].concat());
        assert_basis_eq(&basis, &expected);

        // one symmetry
        let basis = pair.basis.symmetrised(exchange(&pair), |&l, sign| (sign == -1).then_some(l));
        let expected = exchange_states(-1).into_iter().map(|((_, l), terms)| (l, terms));
        assert_basis_eq(&basis, &pair.basis.combined(expected));
    }

    #[test]
    #[should_panic(expected = "exchange partner outside the basis")]
    fn test_partner_outside_basis() {
        let pair = pair();
        let ordered = pair.basis.space().select_unblocked(|s| s[pair.a].0 <= s[pair.b].0);

        ordered.symmetrised(exchange(&pair), |_, sign| Some(sign));
    }

    #[test]
    #[should_panic(expected = "exchange partner in another block")]
    fn test_partner_in_another_block() {
        let pair = pair();
        let basis = pair.basis.space().select(|_| true, |s| s[pair.a].0);

        basis.symmetrised(exchange(&pair), |_, sign| Some(sign));
    }

    #[test]
    #[should_panic(expected = "exchange is not an involution")]
    fn test_exchange_not_involution() {
        let pair = pair();
        let mut exchange = exchange(&pair);
        let doubled = |x: ProductState| {
            let (partner, phase) = exchange(x);
            (partner, 2.0 * phase)
        };

        pair.basis.symmetrised(doubled, |_, sign| Some(sign));
    }

    #[test]
    #[should_panic(expected = "combined state with a term outside the basis of 27 states")]
    fn test_term_outside_basis() {
        pair().basis.combined([((), vec![(27, 1.0)])]);
    }

    #[test]
    #[should_panic(expected = "combined state without terms")]
    fn test_state_without_terms() {
        pair().basis.combined([((), vec![])]);
    }

    #[test]
    #[should_panic(expected = "states 0 and 1 with overlap 0.6")]
    fn test_not_orthogonal() {
        pair().basis.combined([((), vec![(0, 1.0)]), ((), vec![(0, 0.6), (1, 0.8)])]);
    }

    #[test]
    #[should_panic(expected = "combinations of product states read as product states")]
    fn test_elements_of_combinations() {
        both_symmetries(&pair()).element(0);
    }
}
