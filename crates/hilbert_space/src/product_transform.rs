//! Transforms of whole bases: new states that are combinations of the product states of a
//! [`Basis`], e.g. exchange-symmetrised states of identical particles.
//!
//! Unlike a factor transform ([`FactorTransform`](crate::factor_transform::FactorTransform)),
//! a product-level transform does not keep the product structure: operators are assembled in the
//! underlying product states and transformed, `O' = Uᵀ O U`
//! ([`FactorOperator::assemble_transformed`](crate::factor_operator::FactorOperator::assemble_transformed)).
//! Transform factors first where possible and bases last.
//!
//! A [`TransformedBasis`] is blocked by a key of the new labels. Which states it contains is up to
//! the caller: to keep a single symmetry (e.g. only symmetric states of identical bosons), pass
//! only those states; to keep all of them separated, make the symmetry part of the key.
//! [`Basis::symmetrised_states`] gives the states of definite symmetry under an exchange.

use std::collections::{
    BTreeMap,
    HashMap,
};
use std::sync::Arc;

use crate::factor_space::{
    Basis,
    FactorSpace,
};
use crate::space::BasisElementIndices;

/// A new state of a [`TransformedBasis`]: its label and its expansion in the states of the
/// underlying basis.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformedState<L> {
    pub label: L,
    /// Pairs of a state index in the underlying basis and its coefficient.
    pub terms: Vec<(usize, f64)>,
}

impl<L> TransformedState<L> {
    /// Creates the state `Σ c |i⟩` for the pairs `(i, c)` of `terms`, labelled by `label`.
    pub fn new(label: L, terms: Vec<(usize, f64)>) -> Self {
        Self { label, terms }
    }
}

/// A block of a [`TransformedBasis`]: the new states sharing one key.
#[derive(Clone, Debug)]
pub struct TransformedBlock<K, L> {
    key: K,
    offset: usize,
    states: Vec<TransformedState<L>>,
}

impl<K, L> TransformedBlock<K, L> {
    /// Returns the key shared by the states of the block.
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Returns the index of the first state of the block in its basis.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the states, in basis order.
    pub fn states(&self) -> &[TransformedState<L>] {
        &self.states
    }

    /// Returns the number of states.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Returns `true` if the block has no states; blocks of a [`TransformedBasis`] are never
    /// empty.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }
}

/// A basis of combinations of the product states of a [`Basis`], partitioned into blocks by a key
/// of the new labels.
///
/// The new states are meant to be orthonormal; this is not checked. States are indexed `0..len()`
/// in block order, blocks ordered by key, and within a block in the order they were given.
#[derive(Clone, Debug)]
pub struct TransformedBasis<K, L> {
    space: Arc<FactorSpace>,
    elements: Vec<BasisElementIndices>,
    blocks: Vec<TransformedBlock<K, L>>,
}

impl<K, L> TransformedBasis<K, L> {
    /// Returns the factor space of the underlying basis.
    pub fn space(&self) -> &Arc<FactorSpace> {
        &self.space
    }

    /// Returns the factor indices of the underlying states, in the order the terms refer to.
    pub fn elements(&self) -> &[BasisElementIndices] {
        &self.elements
    }

    /// Returns the blocks, ordered by key.
    pub fn blocks(&self) -> &[TransformedBlock<K, L>] {
        &self.blocks
    }

    /// Returns the number of new states.
    pub fn len(&self) -> usize {
        self.blocks.last().map_or(0, |b| b.offset + b.len())
    }

    /// Returns `true` if the basis has no states.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the new states, in basis order.
    pub fn states(&self) -> impl Iterator<Item = &TransformedState<L>> {
        self.blocks.iter().flat_map(|b| &b.states)
    }

    /// Returns new state `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    pub fn state(&self, index: usize) -> &TransformedState<L> {
        assert!(index < self.len(), "state {index} out of a basis of {} states", self.len());

        let block = &self.blocks[self.blocks.partition_point(|b| b.offset <= index) - 1];
        &block.states[index - block.offset]
    }
}

impl<K> Basis<K> {
    /// Returns the basis of the new states `states`, combinations of the states of this basis,
    /// partitioned into blocks by `key` of their labels.
    ///
    /// # Panics
    ///
    /// Panics if a state has no terms or a term refers to a state outside this basis.
    pub fn transformed<K2: Ord, L>(
        &self,
        states: impl IntoIterator<Item = TransformedState<L>>,
        mut key: impl FnMut(&L) -> K2,
    ) -> TransformedBasis<K2, L> {
        let elements: Vec<BasisElementIndices> = self.elements().cloned().collect();

        let mut grouped: BTreeMap<K2, Vec<TransformedState<L>>> = BTreeMap::new();
        for state in states {
            assert!(!state.terms.is_empty(), "transformed state without terms");
            assert!(
                state.terms.iter().all(|&(index, _)| index < elements.len()),
                "transformed state with a term outside the basis of {} states",
                elements.len()
            );

            grouped.entry(key(&state.label)).or_default().push(state);
        }

        let mut offset = 0;
        let blocks = grouped
            .into_iter()
            .map(|(key, states)| {
                let block = TransformedBlock { key, offset, states };
                offset += block.len();

                block
            })
            .collect();

        TransformedBasis {
            space: Arc::clone(self.space()),
            elements,
            blocks,
        }
    }

    /// Returns the states of definite symmetry under the exchange `P|x⟩ = φ(x) |x'⟩`, where
    /// `exchange(x)` gives the factor indices of the partner `x'` and the phase `φ(x)` of the
    /// product state with factor indices `x`.
    ///
    /// For every pair of partners `x ≠ x'` (in order of the first one in this basis) the states
    /// `(|x⟩ + σ φ(x) |x'⟩) / √2` with `σ = 1`, then `σ = -1`; a state that is its own partner is
    /// itself of symmetry `σ = φ(x)`. Pass the result, possibly filtered by
    /// [`Symmetrised::sign`], to [`Basis::transformed`]. E.g. for identical atoms `a`, `b` and a
    /// partial wave `l`, `exchange` swaps the indices of `a` and `b` with the phase `(-1)^l`.
    ///
    /// # Panics
    ///
    /// Panics if a partner is not in this basis, or `exchange` is not an involution: the partner
    /// of `x'` is not `x`, or `φ(x) φ(x') ≠ 1`.
    pub fn symmetrised_states(
        &self,
        mut exchange: impl FnMut(&BasisElementIndices) -> (Vec<usize>, f64),
    ) -> Vec<TransformedState<Symmetrised>> {
        let positions: HashMap<&[usize], usize> = self.elements().enumerate().map(|(i, x)| (&**x, i)).collect();
        let mut partner = |x: &BasisElementIndices| {
            let (indices, phase) = exchange(x);
            let position = *positions.get(&*indices).expect("exchange partner outside the basis");

            (position, phase)
        };

        let mut states = vec![];
        for (i, x) in self.elements().enumerate() {
            let (j, phase) = partner(x);
            let (back, back_phase) = partner(self.element(j));
            assert!(
                back == i && (phase * back_phase - 1.0).abs() < 1e-12,
                "exchange is not an involution"
            );

            if j == i {
                let sign = phase.round() as i32;
                states.push(TransformedState::new(Symmetrised { state: i, sign }, vec![(i, 1.0)]));
            } else if j > i {
                let c = std::f64::consts::FRAC_1_SQRT_2;
                for sign in [1, -1] {
                    let terms = vec![(i, c), (j, sign as f64 * phase * c)];
                    states.push(TransformedState::new(Symmetrised { state: i, sign }, terms));
                }
            }
        }

        states
    }
}

/// Label of a state from [`Basis::symmetrised_states`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symmetrised {
    /// Index in the underlying basis of the first of the partner states.
    pub state: usize,
    /// Symmetry under the exchange, `1` or `-1`.
    pub sign: i32,
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::factor_operator::FactorOperator;
    use crate::factor_space::FactorId;
    use crate::{
        factor_diag_mel,
        factor_mel,
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Level(i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct PartialWave(i32);

    /// Label of a state of definite exchange symmetry `sign` built from `|i j l⟩`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Exchange {
        levels: (i32, i32),
        l: i32,
        sign: i32,
    }

    struct Pair {
        basis: Basis<()>,
        a: FactorId<Level>,
        b: FactorId<Level>,
        l: FactorId<PartialWave>,
    }

    /// Two identical atoms with three levels and a partial wave `l ≤ 2`, all product states
    /// (index `i + 3 j + 9 l`).
    fn pair() -> Pair {
        let mut space = FactorSpace::new();
        let a = space.push_factor((0..3).map(Level).collect());
        let b = space.push_factor((0..3).map(Level).collect());
        let l = space.push_factor((0..3).map(PartialWave).collect());
        let basis = Arc::new(space).select_unblocked(|_| true);

        Pair { basis, a, b, l }
    }

    /// The states of exchange symmetry `sign` under `|i j l⟩ → (-1)^l |j i l⟩`.
    fn exchange_states(sign: i32) -> Vec<TransformedState<Exchange>> {
        let index = |i: i32, j: i32, l: i32| (i + 3 * j + 9 * l) as usize;
        let mut states = vec![];
        for l in 0..3 {
            let phase = sign * if l % 2 == 0 { 1 } else { -1 };
            for j in 0..3 {
                for i in 0..=j {
                    let label = Exchange { levels: (i, j), l, sign };
                    if i < j {
                        let c = std::f64::consts::FRAC_1_SQRT_2;
                        let terms = vec![(index(i, j, l), c), (index(j, i, l), phase as f64 * c)];
                        states.push(TransformedState::new(label, terms));
                    } else if phase == 1 {
                        states.push(TransformedState::new(label, vec![(index(i, i, l), 1.0)]));
                    }
                }
            }
        }

        states
    }

    /// Operator symmetric under the exchange: level energies, a product coupling of the atoms,
    /// and a coupling of `l` to `l ± 2` times the sum of single-atom operators.
    fn symmetric_operator(Pair { a, b, l, .. }: &Pair) -> FactorOperator {
        let energy = |x: FactorId<Level>| factor_diag_mel!([x], |[x]| (x.0 * x.0) as f64 + 0.5);
        let single = |x: FactorId<Level>| factor_mel!([x], |[x]| (x.bra.0 + x.ket.0 + 1) as f64);
        let anisotropy = factor_mel!([*l], |[l]| if (l.bra.0 - l.ket.0).abs() == 2 { 0.3 } else { 0.0 });

        energy(*a) + energy(*b) + single(*a).tensor(&single(*b)) + anisotropy.tensor(&(single(*a) + single(*b)))
    }

    /// Dense `U` with the new states as columns.
    fn dense_transform<K, L>(basis: &TransformedBasis<K, L>) -> Mat<f64> {
        let states: Vec<&TransformedState<L>> = basis.states().collect();
        let mut u = Mat::zeros(basis.elements().len(), states.len());
        for (k, state) in states.iter().enumerate() {
            for &(i, c) in &state.terms {
                u[(i, k)] += c;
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
    fn test_transformed_basis() {
        let pair = pair();
        let states = [exchange_states(1), exchange_states(-1)].concat();
        let basis = pair.basis.transformed(states, |s| s.sign);

        // 3 levels: 6 symmetric and 3 antisymmetric level pairs; (-1)^l swaps them for odd l
        assert_eq!(basis.len(), 27);
        let keys: Vec<i32> = basis.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, [-1, 1]);
        assert_eq!((basis.blocks()[0].len(), basis.blocks()[1].len()), (3 + 6 + 3, 6 + 3 + 6));
        assert_eq!(basis.blocks()[1].offset(), 12);
        assert_eq!(
            basis.state(12).label,
            Exchange {
                levels: (0, 0),
                l: 0,
                sign: 1
            }
        );
        assert_eq!(basis.elements().len(), pair.basis.len());
    }

    #[test]
    fn test_assemble_transformed() {
        let pair = pair();
        let basis = pair
            .basis
            .transformed([exchange_states(1), exchange_states(-1)].concat(), |s| s.sign);
        let u = dense_transform(&basis);

        // an operator without symmetry, against U^T O U
        let (a, l) = (pair.a, pair.l);
        let generic = factor_mel!([a, l], |[a, l]| (7 * a.bra.0 - 2 * a.ket.0 + 3 * l.bra.0 * l.ket.0 + 1)
            as f64);
        let full = generic.assemble(&pair.basis);
        assert_matrix_eq(&generic.assemble_transformed(&basis), &(u.transpose() * &full * &u));

        // a symmetric operator does not couple the symmetries, and its blocks are the diagonal
        // blocks of the whole matrix
        let operator = symmetric_operator(&pair);
        let matrix = operator.assemble_transformed(&basis);
        let expected = u.transpose() * operator.assemble(&pair.basis) * &u;
        assert_matrix_eq(&matrix, &expected);

        let (minus, plus) = (basis.blocks()[0].len(), basis.blocks()[1].len());
        assert!(matrix.submatrix(0, minus, minus, plus).norm_max() <= 1e-14 * expected.norm_max());

        let blocks = operator.assemble_transformed_blocks(&basis);
        assert_matrix_eq(&blocks[0], &matrix.submatrix(0, 0, minus, minus).to_owned());
        assert_matrix_eq(&blocks[1], &matrix.submatrix(minus, minus, plus, plus).to_owned());
    }

    #[test]
    fn test_single_symmetry() {
        // only the symmetric states, blocked by l: the same matrix as the symmetric block above
        let pair = pair();
        let symmetric = pair.basis.transformed(exchange_states(1), |s| s.l);
        let both = pair
            .basis
            .transformed([exchange_states(1), exchange_states(-1)].concat(), |s| s.sign);
        let operator = symmetric_operator(&pair);

        let keys: Vec<i32> = symmetric.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, [0, 1, 2]);

        // both are ordered by l within the symmetric states
        let expected = operator.assemble_transformed_blocks(&both).pop().unwrap();
        assert_matrix_eq(&operator.assemble_transformed(&symmetric), &expected);
    }

    #[test]
    fn test_assemble_transformed_between() {
        // rows: the symmetric states; columns: the product states with l = 2 of another basis of
        // the same space, so the two bases index different underlying states
        let pair = pair();
        let symmetric = pair.basis.transformed(exchange_states(1), |s| s.l);
        let l_two = pair.basis.space().select_unblocked(|labels| labels[pair.l].0 == 2);
        let identity: Vec<_> = (0..l_two.len()).map(|k| TransformedState::new(k, vec![(k, 1.0)])).collect();
        let l_two_transformed = l_two.transformed(identity, |_| 0);

        let (a, l) = (pair.a, pair.l);
        let generic = factor_mel!([a, l], |[a, l]| (7 * a.bra.0 - 2 * a.ket.0 + 3 * l.bra.0 * l.ket.0 + 1)
            as f64);
        let expected = dense_transform(&symmetric).transpose() * generic.assemble_between(&pair.basis, &l_two);

        let matrix = generic.assemble_transformed_between(&symmetric, &l_two_transformed);
        assert_matrix_eq(&matrix, &expected);
    }

    /// Swaps the atoms with the phase `(-1)^l`.
    fn exchange(pair: &Pair) -> impl FnMut(&BasisElementIndices) -> (Vec<usize>, f64) + use<> {
        let (a, b, l) = (pair.a, pair.b, pair.l);
        let space = Arc::clone(pair.basis.space());

        move |x| {
            let mut partner = x.to_vec();
            partner.swap(a.index(), b.index());
            let phase = if space.label(x, l).0 % 2 == 0 { 1.0 } else { -1.0 };

            (partner, phase)
        }
    }

    #[test]
    fn test_symmetrised_states() {
        let pair = pair();
        let states = pair.basis.symmetrised_states(exchange(&pair));

        // reference: the hand-built states in the helper's convention, the partner with the smaller
        // index first with a positive coefficient (the overall phase of a state is free)
        let mut expected: Vec<TransformedState<Symmetrised>> = [exchange_states(1), exchange_states(-1)]
            .concat()
            .into_iter()
            .map(|s| {
                let mut terms = s.terms;
                terms.sort_by_key(|&(i, _)| i);
                let phase = terms[0].1.signum();
                terms.iter_mut().for_each(|(_, c)| *c *= phase);

                let label = Symmetrised {
                    state: terms[0].0,
                    sign: s.label.sign,
                };
                TransformedState::new(label, terms)
            })
            .collect();
        expected.sort_by_key(|s| (s.label.state, -s.label.sign));

        assert_eq!(states, expected);
    }

    #[test]
    #[should_panic(expected = "exchange partner outside the basis")]
    fn test_partner_outside_basis() {
        let pair = pair();
        let (a, b) = (pair.a, pair.b);
        let ordered = Pair {
            basis: pair.basis.space().select_unblocked(|s| s[a].0 <= s[b].0),
            ..pair
        };

        ordered.basis.symmetrised_states(exchange(&ordered));
    }

    #[test]
    #[should_panic(expected = "exchange is not an involution")]
    fn test_exchange_not_involution() {
        let pair = pair();
        let mut exchange = exchange(&pair);

        pair.basis.symmetrised_states(|x| {
            let (partner, phase) = exchange(x);
            (partner, 2.0 * phase)
        });
    }

    #[test]
    #[should_panic(expected = "transformed state with a term outside the basis of 27 states")]
    fn test_term_outside_basis() {
        pair().basis.transformed([TransformedState::new((), vec![(27, 1.0)])], |_| 0);
    }

    #[test]
    #[should_panic(expected = "transformed state without terms")]
    fn test_state_without_terms() {
        pair().basis.transformed([TransformedState::new((), vec![])], |_| 0);
    }
}
