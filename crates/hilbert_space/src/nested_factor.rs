//! Factors of a space replaced by one factor made of a basis of them, e.g. the rotation and the
//! spins of a molecule by its field-dressed states.
//!
//! [`FactorSpace::subspace`] gives the space of some of the factors, in which the new states are
//! selected, combined or calculated ([`Basis::eigenstates`]). [`FactorSpace::replaced`] puts them
//! back as a single *nested* factor with labels of its own. The new states have in general no
//! definite labels of the inner factors, so selections use the labels of the nested factor.
//!
//! Operators need no transform: they are written with the handles of the inner factors, and
//! assembling them in the new space gives `Uᵀ O U`, with the new states as columns of `U`. If
//! states are left out, this is the projection of `O` onto the ones that are kept.
//!
//! # Examples
//!
//! The eigenstates of two coupled spins `1/2` (labelled by `2 m`) next to another factor:
//!
//! ```
//! use std::sync::Arc;
//!
//! use hilbert_space::factor_space::FactorSpace;
//! use hilbert_space::{
//!     factor_diag_mel,
//!     factor_mel,
//! };
//!
//! let mut space = FactorSpace::new();
//! let s = space.push_factor(vec![-1, 1]);
//! let l = space.push_factor(vec![0_u32, 1, 2]);
//! let i = space.push_factor(vec![-1, 1]);
//!
//! let s_dot_i = factor_mel!([s, i], |[s, i]| match (s.bra - s.ket, i.bra - i.ket) {
//!     (0, 0) => 0.25 * (s.bra * i.bra) as f64,
//!     (2, -2) | (-2, 2) => 0.5,
//!     _ => 0.0,
//! });
//! let spins =
//!     Arc::new(space.subspace([s.erase(), i.erase()])).select(|_| true, |x| (x[s] + x[i]) / 2);
//! let coupled = spins.eigenstates(&s_dot_i);
//!
//! // labelled by the total projection and the energy
//! let labels = (coupled.basis.blocks().iter())
//!     .flat_map(|block| block.range().map(|k| (*block.key(), coupled.energies[k])))
//!     .collect();
//! let (space, pair) = space.replaced(&coupled.basis, labels);
//!
//! // the factors are the pair and `l`, whose handle stays valid
//! let basis = Arc::new(space).select_unblocked(|x| x[pair].0 == 0 && x[l] == 1);
//! assert_eq!(basis.len(), 2);
//!
//! let matrix = s_dot_i.assemble(&basis);
//! assert!((matrix[(0, 0)] + 0.75).abs() < 1e-15);
//! assert!((matrix[(1, 1)] - 0.25).abs() < 1e-15);
//!
//! // `s_z` couples the singlet to the triplet
//! let s_z = factor_diag_mel!([s], |[s]| 0.5 * s as f64).assemble(&basis);
//! assert!((s_z[(0, 1)].abs() - 0.5).abs() < 1e-15);
//! ```

use std::sync::Arc;

use crate::factor_space::{
    AnyFactorId,
    Basis,
    FactorId,
    FactorKey,
    FactorSpace,
};
use crate::space::{
    DynSubspaceElement,
    SubspaceBasis,
};

impl FactorSpace {
    /// Returns the space of the factors `ids` of this space, in the given order.
    ///
    /// The factors keep their keys, so their handles and the operators acting on them are valid
    /// in both spaces.
    ///
    /// # Panics
    ///
    /// Panics if `ids` is empty or lists a factor twice, or an id is not one of a factor of this
    /// space.
    pub fn subspace(&self, ids: impl IntoIterator<Item = AnyFactorId>) -> FactorSpace {
        let mut subspace = FactorSpace::new();
        for id in ids {
            let position = self.position_of(id);
            assert!(!subspace.keys.contains(&id.key()), "factor listed twice in a subspace");

            subspace.keys.push(id.key());
            subspace.factors.push(self.factors[position].clone());
        }
        assert!(!subspace.keys.is_empty(), "subspace without factors");
        subspace.nested = (self.nested.iter())
            .filter(|(key, _)| subspace.keys.contains(key))
            .cloned()
            .collect();

        subspace
    }

    /// Appends a nested factor whose states are the states of `basis`, a basis of another space,
    /// with the labels `labels`, and returns its handle.
    ///
    /// Operators acting on the factors of that space are assembled in this one as they are, see
    /// the [module documentation](crate::nested_factor). They can't tell apart two factors made of
    /// the same inner factors, so those can be in a space only once; for a copy push the labels as
    /// an ordinary factor, on which
    /// [`FactorOperator::from_matrix`](crate::factor_operator::FactorOperator::from_matrix) takes
    /// the matrix of an operator in `basis`.
    ///
    /// # Panics
    ///
    /// Panics if `basis` is empty, the number of labels differs from the number of its states, or
    /// a factor of its space is already in this space, also inside a nested factor.
    pub fn push_basis<K, L: DynSubspaceElement>(&mut self, basis: &Basis<K>, labels: Vec<L>) -> FactorId<L> {
        check_labels(basis, &labels);
        let keys = self.all_keys();
        assert!(
            basis.space().all_keys().iter().all(|key| !keys.contains(key)),
            "basis of factors that are already in the space"
        );

        let id = self.push_factor(labels);
        self.nested.push((id.erase().key(), Arc::new(basis.unblocked())));

        id
    }

    /// Returns the keys of the factors of this space and of those inside nested factors.
    fn all_keys(&self) -> Vec<FactorKey> {
        let inner = self.nested.iter().flat_map(|(_, basis)| basis.space().all_keys());

        self.keys.iter().copied().chain(inner).collect()
    }

    /// Returns the space with the factors of the space of `basis` replaced by one factor, whose
    /// states are the states of `basis` with the labels `labels`, and the handle of that factor.
    ///
    /// `basis` is a basis of a [`Self::subspace`] of this space, of product states or of
    /// combinations of them. The new factor takes the position of the first replaced factor; the
    /// other factors keep their order and keys, so their handles stay valid. Their positions may
    /// change ([`Self::position`]).
    ///
    /// Operators acting on the replaced factors stay valid too, see the
    /// [module documentation](crate::nested_factor). The labels of the replaced factors can't be
    /// read in the new space.
    ///
    /// # Panics
    ///
    /// Panics if `basis` is empty, the number of labels differs from the number of its states, or
    /// a factor of its space is not a factor of this space.
    pub fn replaced<K, L: DynSubspaceElement>(&self, basis: &Basis<K>, labels: Vec<L>) -> (FactorSpace, FactorId<L>) {
        check_labels(basis, &labels);
        let inner_keys = basis.space().keys();
        assert!(
            inner_keys.iter().all(|key| self.keys.contains(key)),
            "basis of factors that are not factors of the space"
        );

        let key = FactorKey::next();
        let position = (self.keys.iter())
            .position(|key| inner_keys.contains(key))
            .expect("a space with a nonempty basis has factors");
        let mut space = FactorSpace::new();
        for (&key, factor) in self.keys.iter().zip(&self.factors) {
            if !inner_keys.contains(&key) {
                space.keys.push(key);
                space.factors.push(factor.clone());
            }
        }
        // no replaced factor precedes `position`, so it is the same in both spaces
        space.keys.insert(position, key);
        space.factors.insert(position, SubspaceBasis::new(labels));
        space.nested = (self.nested.iter())
            .filter(|(key, _)| space.keys.contains(key))
            .cloned()
            .collect();
        space.nested.push((key, Arc::new(basis.unblocked())));

        (space, FactorId::new(position, key))
    }
}

/// Panics unless `basis` has states and `labels` one label for each of them.
fn check_labels<K, L>(basis: &Basis<K>, labels: &[L]) {
    assert!(!basis.is_empty(), "nested factor of an empty basis");
    assert_eq!(
        basis.len(),
        labels.len(),
        "nested factor with {} states but {} labels",
        basis.len(),
        labels.len()
    );
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::eigenstates::Eigenstates;
    use crate::factor_operator::FactorOperator;
    use crate::factor_space::ProductState;
    use crate::{
        factor_diag_mel,
        factor_mel,
    };

    /// Label of the state of a nested factor, its number.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct Dressed(usize);

    /// A space with the factors `n`, `l`, `s`, `q` of 4, 3, 2 and 2 states, in this order.
    struct Spaces {
        space: FactorSpace,
        n: FactorId<i32>,
        l: FactorId<u32>,
        s: FactorId<i8>,
        q: FactorId<bool>,
    }

    fn spaces() -> Spaces {
        let mut space = FactorSpace::new();
        let n = space.push_factor(vec![0, 1, 2, 3]);
        let l = space.push_factor(vec![0_u32, 1, 2]);
        let s = space.push_factor(vec![-1_i8, 1]);
        let q = space.push_factor(vec![false, true]);

        Spaces { space, n, l, s, q }
    }

    impl Spaces {
        /// Operators on one factor each, none of them symmetric or diagonal.
        fn on_n(&self) -> FactorOperator {
            factor_mel!([self.n], |[n]| (n.bra * n.bra - 2 * n.ket + 1) as f64)
        }

        fn on_l(&self) -> FactorOperator {
            factor_mel!([self.l], |[l]| 3.0 * l.bra as f64 - l.ket as f64 + 0.5)
        }

        fn on_s(&self) -> FactorOperator {
            factor_mel!([self.s], |[s]| (2 * s.bra + s.ket) as f64 + 0.25)
        }

        fn on_q(&self) -> FactorOperator {
            factor_diag_mel!([self.q], |[q]| if q { 2.0 } else { -1.0 })
        }

        /// A symmetric operator that mixes all states of `n` and `s`.
        fn hamiltonian(&self) -> FactorOperator {
            factor_mel!([self.n, self.s], |[n, s]| {
                let diagonal = if n.is_diagonal() && s.is_diagonal() {
                    (n.bra * n.bra) as f64 + 0.3 * s.bra as f64
                } else {
                    0.0
                };

                diagonal + 0.4 / (1 + (n.bra - n.ket).abs()) as f64 + 0.1 * (s.bra * s.ket) as f64
            })
        }

        /// The lowest `count` eigenstates of the Hamiltonian of `n` and `s`. The order of the
        /// factors is not that of the space.
        fn eigenstates(&self, count: usize) -> Eigenstates<()> {
            Arc::new(self.space.subspace([self.s.erase(), self.n.erase()]))
                .select_unblocked(|_| true)
                .eigenstates(&self.hamiltonian())
                .truncated(|_, rank, _| rank < count)
        }

        /// An operator on `n` and `l` that is not a product of operators on them.
        fn on_n_l(&self) -> FactorOperator {
            factor_mel!([self.n, self.l], |[n, l]| {
                1.0 / (1 + n.bra + 2 * n.ket + 3 * (l.bra * l.ket) as i32) as f64 + (n.bra * l.ket as i32) as f64
            })
        }

        /// Operators with parts that act inside and outside of the pair `n`, `s`.
        fn operators_across(&self) -> Vec<FactorOperator> {
            let on_s_q = factor_mel!([self.q, self.s], |[q, s]| {
                if q.bra == q.ket {
                    s.bra as f64 + 0.5
                } else {
                    0.3 * s.ket as f64
                }
            });
            let on_three = factor_mel!([self.l, self.s, self.n], |[l, s, n]| {
                (n.bra + 2 * l.ket as i32) as f64 / (3 + s.bra * s.ket + l.bra as i8 + n.ket as i8) as f64
            });
            let diagonal = factor_diag_mel!([self.n, self.q], |[n, q]| if q { n as f64 } else { 1.5 });

            vec![
                self.on_n_l(),
                diagonal,
                self.on_n_l().tensor(&self.on_q()),
                // linked by the pair: one inside of it, both across
                self.on_n_l().tensor(&self.on_s()),
                self.on_n_l().tensor(&on_s_q),
                on_three.clone(),
                2.0 * on_three + self.on_l() * 0.5 + self.on_n(),
            ]
        }

        /// Operators inside `n`, `s`, on the other factors, and products of them.
        fn operators(&self) -> Vec<FactorOperator> {
            let inside = factor_mel!([self.s, self.n], |[s, n]| (s.bra as i32 * n.ket + 2 * n.bra) as f64 + 0.5);

            vec![
                self.on_n(),
                self.on_s(),
                self.on_l().tensor(&self.on_q()),
                self.hamiltonian(),
                inside.tensor(&self.on_l()),
                self.on_n().tensor(&self.on_s()),
                self.on_q().tensor(&self.on_s()).tensor(&self.on_l()).tensor(&self.on_n()),
                2.0 * self.on_n().tensor(&self.on_q()) + self.on_l() + inside * -0.5,
            ]
        }
    }

    fn labels(count: usize) -> Vec<Dressed> {
        (0..count).map(Dressed).collect()
    }

    fn assert_close(actual: &Mat<f64>, expected: &Mat<f64>) {
        assert_eq!((actual.nrows(), actual.ncols()), (expected.nrows(), expected.ncols()));
        let scale = expected.norm_max();
        assert!(scale > 0.1, "reference without elements");

        let error = (actual - expected).norm_max();
        assert!(error <= 1e-14 * scale, "error {error:e} for elements up to {scale:e}");
    }

    /// The states of `basis`, a basis of the space with the factors `d`, `l`, `q`, as columns
    /// expanded in the product states of `n`, `l`, `s`, `q`, with the first factor fastest.
    fn dense_states<K>(inner: &Basis<()>, basis: &Basis<K>) -> Mat<f64> {
        let mut u = Mat::zeros(4 * 3 * 2 * 2, basis.len());
        for (k, x) in basis.elements().enumerate() {
            let &[d, l, q] = x.indices() else { unreachable!() };
            for (sn, c) in inner.terms(d) {
                let &[s, n] = sn.indices() else { unreachable!() };
                u[(n + 4 * (l + 3 * (s + 2 * q)), k)] += c;
            }
        }

        u
    }

    #[test]
    fn test_spaces() {
        let spaces = spaces();
        let Spaces { space, n, l, s, q } = &spaces;

        let subspace = space.subspace([q.erase(), n.erase()]);
        assert_eq!(subspace.size(), 8);
        assert_eq!((subspace.position(*q), subspace.position(*n)), (0, 1));
        assert!(subspace.factor_labels(*n).eq(&[0, 1, 2, 3]));

        let (new_space, d) = space.replaced(&spaces.eigenstates(3).basis, labels(3));
        assert_eq!(new_space.size(), 3 * 3 * 2);
        // at the position of `n`, the first replaced factor; `q` moves to the one of `s`
        assert_eq!(
            [new_space.position(d), new_space.position(*l), new_space.position(*q)],
            [0, 1, 2]
        );
        assert_eq!((q.index(), s.index()), (3, 2));
        assert!(new_space.factor_labels(d).eq(&labels(3)));

        let basis = Arc::new(new_space).select(|x| x[d].0 > 0 && x[*l] != 1, |x| x[*q]);
        assert_eq!(basis.len(), 2 * 2 * 2);
        for block in basis.blocks() {
            assert!(
                block
                    .range()
                    .all(|i| basis.element(i)[*q] == *block.key() && basis.element(i)[d].0 > 0)
            );
        }
    }

    /// Several factors replaced by all or some eigenstates: `Uᵀ O U` with the dense `U` and the
    /// operator assembled in the original space.
    #[test]
    fn test_assemble() {
        let spaces = spaces();
        let full = Arc::new(
            spaces
                .space
                .subspace([spaces.n.erase(), spaces.l.erase(), spaces.s.erase(), spaces.q.erase()]),
        )
        .select_unblocked(|_| true);

        for count in [8, 3] {
            let dressed = spaces.eigenstates(count);
            let (space, d) = spaces.space.replaced(&dressed.basis, labels(count));
            let space = Arc::new(space);
            let (l, q) = (spaces.l, spaces.q);
            let basis = space.select(|x| x[l] as usize + x[d].0 != 1, |x| x[q]);
            let other = space.select_unblocked(|x| x[l] > 0);
            let (u, v) = (dense_states(&dressed.basis, &basis), dense_states(&dressed.basis, &other));

            for operator in [spaces.operators(), spaces.operators_across()].concat() {
                let matrix = operator.assemble(&full);

                assert_close(&operator.assemble(&basis), &(u.transpose() * &matrix * &u));
                assert_close(&operator.assemble_between(&basis, &other), &(u.transpose() * &matrix * &v));

                let whole = operator.assemble(&basis);
                let blocks = operator.assemble_blocks(&basis);
                assert_eq!(blocks.len(), basis.blocks().len());
                for (block, actual) in basis.blocks().iter().zip(&blocks) {
                    let (offset, len) = (block.offset(), block.len());
                    assert_eq!(*actual, whole.submatrix(offset, offset, len, len).to_owned());
                }
            }

            // the states are eigenstates of the Hamiltonian they were calculated from
            let energies = spaces.hamiltonian().assemble(&basis);
            let expected = Mat::from_fn(basis.len(), basis.len(), |i, j| {
                if i == j {
                    dressed.energies[basis.element(i)[d].0]
                } else {
                    0.0
                }
            });
            assert_close(&energies, &expected);
        }
    }

    /// The projection of `A(n) ⊗ B(s)` onto the kept states is not the product of the projections
    /// of `A` and `B`, which only agree if all states are kept.
    #[test]
    fn test_product_inside_truncated_factor() {
        let spaces = spaces();
        let product = spaces.on_n().tensor(&spaces.on_s());

        for (count, is_equal) in [(8, true), (3, false)] {
            let dressed = spaces.eigenstates(count).basis;
            let (space, _) = spaces.space.replaced(&dressed, labels(count));
            let basis = Arc::new(space).select_unblocked(|x| x[spaces.l] == 0 && !x[spaces.q]);

            // the product calculated before the projection, in the original factors
            let matrix = product.assemble(&basis);
            assert_close(&matrix, &product.assemble(&dressed));

            let separate = spaces.on_n().assemble(&basis) * spaces.on_s().assemble(&basis);
            let difference = (&matrix - separate).norm_max() / matrix.norm_max();
            assert_eq!(difference < 1e-14, is_equal, "{difference:e}");
            assert!(is_equal || difference > 1e-2, "{difference:e}");
        }
    }

    /// The orthonormal combinations of the states of `basis` given by the first `count` columns of
    /// a rotation without symmetry, so that errors of indices and transposition show up.
    fn rotated(basis: &Basis<()>, count: usize) -> (Basis<()>, Mat<f64>) {
        let size = basis.len();
        let mut u = Mat::<f64>::identity(size, size);
        for k in 1..size {
            let (sin, cos) = (0.4 + 0.3 * k as f64).sin_cos();
            let plane = Mat::from_fn(size, size, |i, j| match (i, j) {
                _ if (i, j) == (k - 1, k - 1) || (i, j) == (k, k) => cos,
                _ if (i, j) == (k, k - 1) => sin,
                _ if (i, j) == (k - 1, k) => -sin,
                _ => f64::from(u8::from(i == j)),
            });
            u = u * plane;
        }
        let states = (0..count).map(|k| ((), (0..size).map(|i| (i, u[(i, k)])).collect()));

        (basis.combined(states), u.subcols(0, count).to_owned())
    }

    /// One factor, first or not in the space, replaced by combinations of its states, against
    /// `(U ⊗ I)ᵀ O (U ⊗ I)`.
    #[test]
    fn test_one_factor_replaced() {
        fn check<T: DynSubspaceElement>(spaces: &Spaces, factor: FactorId<T>, count: usize) {
            let states = Arc::new(spaces.space.subspace([factor.erase()])).select_unblocked(|_| true);
            let (states, u) = rotated(&states, count);
            let (space, d) = spaces.space.replaced(&states, labels(count));
            assert_eq!(space.position(d), spaces.space.position(factor));
            let basis = Arc::new(space).select(|x| x[spaces.s] == 1 || !x[spaces.q], |x| x[spaces.q]);

            let factors = [spaces.n.erase(), spaces.l.erase(), spaces.s.erase(), spaces.q.erase()];
            let full = Arc::new(spaces.space.subspace(factors)).select_unblocked(|_| true);
            let position = spaces.space.position(factor);
            let u = Mat::from_fn(full.len(), basis.len(), |i, k| {
                let (x, y) = (full.element(i).indices(), basis.element(k).indices());
                let is_equal = (0..x.len()).all(|p| p == position || x[p] == y[p]);

                if is_equal { u[(x[position], y[position])] } else { 0.0 }
            });

            for operator in [spaces.operators(), spaces.operators_across()].concat() {
                let expected = u.transpose() * operator.assemble(&full) * &u;

                assert_close(&operator.assemble(&basis), &expected);
                for (block, actual) in basis.blocks().iter().zip(operator.assemble_blocks(&basis)) {
                    let (offset, len) = (block.offset(), block.len());
                    let difference = actual - expected.submatrix(offset, offset, len, len);
                    assert!(difference.norm_max() <= 1e-14 * expected.norm_max());
                }
            }
        }

        let spaces = spaces();
        check(&spaces, spaces.n, 4);
        check(&spaces, spaces.n, 2);
        check(&spaces, spaces.l, 2);
    }

    /// Selected product states as one factor give the matrices of the original space exactly.
    #[test]
    fn test_product_states() {
        let spaces = spaces();
        let (n, l, s, q) = (spaces.n, spaces.l, spaces.s, spaces.q);
        let is_selected = |n: i32, s: i8| (n + s as i32).rem_euclid(2) == 0;

        let inner = Arc::new(spaces.space.subspace([n.erase(), s.erase()])).select_unblocked(|x| is_selected(x[n], x[s]));
        let pairs: Vec<_> = (0..inner.len()).map(|i| (inner.element(i)[n], inner.element(i)[s])).collect();
        let (space, d) = spaces.space.replaced(&inner, pairs);
        let basis = Arc::new(space).select_unblocked(|_| true);

        // the same states in the same order: `n`, `s`, then `l`, `q`
        let flat = Arc::new(spaces.space.subspace([n.erase(), s.erase(), l.erase(), q.erase()]));
        let flat = flat.select_unblocked(|x| is_selected(x[n], x[s]));
        assert!(
            (0..flat.len()).all(|i| basis.element(i)[d] == (flat.element(i)[n], flat.element(i)[s])
                && basis.element(i)[l] == flat.element(i)[l])
        );

        for operator in spaces.operators() {
            assert_eq!(operator.assemble(&basis), operator.assemble(&flat));
        }
    }

    /// A nested factor and `l` replaced again: operators on the factors inside at both depths, on
    /// the inner nested factor, and products of them, against combinations in the space with only
    /// the inner nested factor.
    #[test]
    fn test_nested_twice() {
        let spaces = spaces();
        let l = spaces.l;
        let (space, d) = spaces.space.replaced(&spaces.eigenstates(3).basis, labels(3));

        let on_d = FactorOperator::from_matrix(d, Mat::from_fn(3, 3, |i, j| (2 * i) as f64 - 0.7 * j as f64));
        let mixing = factor_mel!([d, l], |[d, l]| {
            let diagonal = if d.is_diagonal() && l.is_diagonal() {
                (3 * d.bra.0) as f64 + l.bra as f64
            } else {
                0.0
            };

            diagonal + 0.2 * ((1 + d.bra.0 * d.ket.0) as u32 + l.bra * l.ket) as f64
        });
        let outer_states = Arc::new(space.subspace([d.erase(), l.erase()]))
            .select_unblocked(|_| true)
            .eigenstates(&mixing)
            .truncated(|_, rank, _| rank < 4);
        let (outer_space, _) = space.replaced(&outer_states.basis, labels(4));
        let basis = Arc::new(outer_space).select_unblocked(|x| x[spaces.q]);

        // `q` is only a factor for the operators on it, so its one selected state gives a number
        let reference = |operator: &FactorOperator| operator.assemble(&outer_states.basis);
        for operator in [
            spaces.on_n(),
            on_d.clone(),
            spaces.on_l().tensor(&spaces.on_n()),
            on_d.tensor(&spaces.on_l()),
            spaces.hamiltonian().tensor(&spaces.on_l()),
            spaces.on_n_l(),
            mixing,
        ] {
            assert_close(&operator.assemble(&basis), &reference(&operator));
            assert_close(
                &operator.tensor(&spaces.on_q()).assemble(&basis),
                &(reference(&operator) * 2.0),
            );
        }

        // across the outer nested factor, on `n` two levels inside of it and on `q`
        let across = factor_mel!([spaces.q, spaces.n], |[q, n]| {
            let on_q = if q.bra && q.ket { 2.0 } else { 7.0 };

            on_q * (n.bra * n.bra - 2 * n.ket + 1) as f64
        });
        assert_close(&across.assemble(&basis), &(reference(&spaces.on_n()) * 2.0));
    }

    /// The space with `n`, `s` and `l`, `q` replaced by two nested factors, and their bases.
    fn two_nested_factors(spaces: &Spaces) -> (FactorSpace, Basis<()>, Basis<()>) {
        let first = spaces.eigenstates(3).basis;
        let second = Arc::new(spaces.space.subspace([spaces.l.erase(), spaces.q.erase()]))
            .select_unblocked(|x| x[spaces.l] < 2 || x[spaces.q]);
        let (space, _) = spaces.space.replaced(&first, labels(3));
        let (space, _) = space.replaced(&second, labels(second.len()));

        (space, first, second)
    }

    /// Products of operators inside different nested factors are products of their matrices.
    #[test]
    fn test_two_nested_factors() {
        let spaces = spaces();
        let (space, first, second) = two_nested_factors(&spaces);
        let basis = Arc::new(space).select_unblocked(|_| true);
        assert_eq!(basis.len(), 3 * 5);

        let on_first = spaces.on_n().tensor(&spaces.on_s());
        let on_second = spaces.on_l().tensor(&spaces.on_q());
        let (a, b) = (on_first.assemble(&first), on_second.assemble(&second));
        let expected = Mat::from_fn(15, 15, |i, j| a[(i % 3, j % 3)] * b[(i / 3, j / 3)]);

        assert_close(&on_first.tensor(&on_second).assemble(&basis), &expected);
    }

    /// Parts that act inside both nested factors: `Uᵀ O U` with `U` the product of both bases.
    #[test]
    fn test_across_two_nested_factors() {
        let spaces = spaces();
        let (space, first, second) = two_nested_factors(&spaces);
        let basis = Arc::new(space).select_unblocked(|_| true);
        let full = Arc::new(
            spaces
                .space
                .subspace([spaces.n.erase(), spaces.l.erase(), spaces.s.erase(), spaces.q.erase()]),
        )
        .select_unblocked(|_| true);

        let mut u = Mat::<f64>::zeros(full.len(), basis.len());
        for (k, x) in basis.elements().enumerate() {
            for (sn, a) in first.terms(x.indices()[0]) {
                for (lq, b) in second.terms(x.indices()[1]) {
                    u[(
                        sn.indices()[1] + 4 * (lq.indices()[0] + 3 * (sn.indices()[0] + 2 * lq.indices()[1])),
                        k,
                    )] += a * b;
                }
            }
        }

        for operator in spaces.operators_across() {
            assert_close(&operator.assemble(&basis), &(u.transpose() * operator.assemble(&full) * &u));
        }
    }

    /// A nested factor alone replaced by combinations of its states, for operators inside of it and
    /// also on another factor.
    #[test]
    fn test_nested_factor_replaced() {
        let spaces = spaces();
        let (space, d) = spaces.space.replaced(&spaces.eigenstates(3).basis, labels(3));
        let states = Arc::new(space.subspace([d.erase()])).select_unblocked(|_| true);
        let (states, u) = rotated(&states, 2);
        let (rotated_space, _) = space.replaced(&states, labels(2));

        let basis = Arc::new(space).select_unblocked(|x| x[spaces.q]);
        let rotated_basis = Arc::new(rotated_space).select_unblocked(|x| x[spaces.q]);
        // `d` is the first factor, so the combinations are made in groups of its states
        let u = Mat::from_fn(9, 6, |i, k| if i / 3 == k / 2 { u[(i % 3, k % 2)] } else { 0.0 });
        for operator in [spaces.on_n().tensor(&spaces.on_s()), spaces.on_n_l()] {
            assert_close(
                &operator.assemble(&rotated_basis),
                &(u.transpose() * operator.assemble(&basis) * &u),
            );
        }
    }

    /// Labels and indices are read at the positions that the factors have after a replacement.
    #[test]
    fn test_states_with_shifted_factors() {
        let spaces = spaces();
        let (space, d) = spaces.space.replaced(&spaces.eigenstates(2).basis, labels(2));
        let (l, q) = (spaces.l, spaces.q);
        assert_ne!(space.position(q), q.index());

        let basis = Arc::new(space).select_unblocked(|_| true);
        for (i, x) in basis.elements().enumerate() {
            // `d` fastest, then `l`, `q`
            let expected = [i % 2, (i / 2) % 3, i / 6];
            assert_eq!(*x.indices(), expected);
            assert_eq!([x.index_of(d), x.index_of(l), x.index_of(q)], expected);
            assert_eq!(
                (x[d], x[l], x[q]),
                (Dressed(expected[0]), expected[1] as u32, expected[2] == 1)
            );

            let [d_index, l_index, q_index] = expected;
            assert_eq!(x.swapped([(d.erase(), q.erase())]), [q_index, l_index, d_index]);
        }
    }

    /// Handles are told apart by their factors, not by the positions they were created with.
    #[test]
    fn test_factor_pushed_after_replacement() {
        let spaces = spaces();
        let (mut space, _) = spaces.space.replaced(&spaces.eigenstates(2).basis, labels(2));
        let p = space.push_factor(vec![0_u8, 1]);
        assert_eq!((p.index(), spaces.q.index()), (3, 3));

        let on_p = factor_mel!([p], |[p]| p.bra as f64 + 2.0 * p.ket as f64 + 1.0);
        let basis = Arc::new(space).select_unblocked(|x| x[spaces.l] == 0);
        let matrix = spaces.on_q().tensor(&on_p).assemble(&basis);

        let expected = Mat::from_fn(8, 8, |i, j| {
            // `d` fastest, then `q`, `p`
            let [[d, q, p], [d_ket, q_ket, p_ket]] = [i, j].map(|x| [x % 2, (x / 2) % 2, x / 4]);
            if d != d_ket || q != q_ket {
                return 0.0;
            }

            [-1.0, 2.0][q] * (p as f64 + 2.0 * p_ket as f64 + 1.0)
        });
        assert_eq!(matrix, expected);
    }

    /// Building the space from the bottom up gives the same states as replacing its factors.
    #[test]
    fn test_push_basis() {
        let spaces = spaces();
        let (l, q) = (spaces.l, spaces.q);
        let eigenstates = spaces.eigenstates(3).basis;
        let (replaced, _) = spaces.space.replaced(&eigenstates, labels(3));
        let expected = Arc::new(replaced).select_unblocked(|x| x[l] > 0);

        let mut space = spaces.space.subspace([l.erase(), q.erase()]);
        let d = space.push_basis(&eigenstates, labels(3));
        assert_eq!(space.position(d), 2);
        assert!(space.factor_labels(d).eq(&labels(3)));

        // `d` is the last factor instead of the first one
        let basis = Arc::new(space).select_unblocked(|x| x[l] > 0);
        let order: Vec<usize> = (basis.elements())
            .map(|x| {
                let is_same = |y: &ProductState| {
                    (x.index_of(l), x.index_of(q), x[d].0) == (y.index_of(l), y.index_of(q), y.indices()[0])
                };
                expected.elements().position(|y| is_same(&y)).expect("the same states")
            })
            .collect();
        for operator in [spaces.operators(), spaces.operators_across()].concat() {
            let matrix = operator.assemble(&expected);
            let matrix = Mat::from_fn(order.len(), order.len(), |i, j| matrix[(order[i], order[j])]);

            assert_close(&operator.assemble(&basis), &matrix);
        }
    }

    #[test]
    #[should_panic(expected = "basis of factors that are already in the space")]
    fn test_push_basis_twice() {
        let spaces = spaces();
        let eigenstates = spaces.eigenstates(3).basis;
        let mut space = FactorSpace::new();
        space.push_basis(&eigenstates, labels(3));

        space.push_basis(&eigenstates, labels(3));
    }

    #[test]
    fn test_from_matrix() {
        let spaces = spaces();
        let matrix = Mat::from_fn(4, 4, |i, j| (i * i) as f64 - 2.0 * j as f64 + 1.0);
        let operator = FactorOperator::from_matrix(spaces.n, matrix).tensor(&spaces.on_l());
        let expected = spaces.on_n().tensor(&spaces.on_l());

        let basis = Arc::new(spaces.space).select(|x| x[spaces.s] == 1, |x| x[spaces.q]);
        assert_eq!(operator.assemble(&basis), expected.assemble(&basis));
    }

    #[test]
    #[should_panic(expected = "matrix of an operator is not square")]
    fn test_from_matrix_not_square() {
        FactorOperator::from_matrix(spaces().n, Mat::zeros(4, 3));
    }

    #[test]
    #[should_panic(expected = "matrix of another size than its factor")]
    fn test_from_matrix_wrong_size() {
        let Spaces { space, n, .. } = spaces();

        FactorOperator::from_matrix(n, Mat::zeros(3, 3)).assemble(&Arc::new(space).select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "subspace without factors")]
    fn test_empty_subspace() {
        spaces().space.subspace([]);
    }

    #[test]
    #[should_panic(expected = "factor listed twice in a subspace")]
    fn test_subspace_factor_twice() {
        let Spaces { space, n, .. } = spaces();

        space.subspace([n.erase(), n.erase()]);
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_subspace_of_another_space() {
        spaces().space.subspace([spaces().n.erase()]);
    }

    #[test]
    #[should_panic(expected = "nested factor with 3 states but 2 labels")]
    fn test_replaced_label_count() {
        let spaces = spaces();

        spaces.space.replaced(&spaces.eigenstates(3).basis, labels(2));
    }

    #[test]
    #[should_panic(expected = "nested factor of an empty basis")]
    fn test_replaced_by_empty_basis() {
        let spaces = spaces();

        spaces.space.replaced(&spaces.eigenstates(0).basis, labels(0));
    }

    #[test]
    #[should_panic(expected = "basis of factors that are not factors of the space")]
    fn test_replaced_by_basis_of_another_space() {
        spaces().space.replaced(&spaces().eigenstates(3).basis, labels(3));
    }

    /// The factors are gone after the first replacement.
    #[test]
    #[should_panic(expected = "basis of factors that are not factors of the space")]
    fn test_replaced_twice() {
        let spaces = spaces();
        let dressed = spaces.eigenstates(3).basis;
        let (space, _) = spaces.space.replaced(&dressed, labels(3));

        space.replaced(&dressed, labels(3));
    }

    #[test]
    #[should_panic(expected = "factor id of a factor inside a nested factor")]
    fn test_label_of_inner_factor() {
        let spaces = spaces();
        let (space, _) = spaces.space.replaced(&spaces.eigenstates(3).basis, labels(3));

        Arc::new(space).select_unblocked(|x| x[spaces.n] == 0);
    }

    #[test]
    #[should_panic(expected = "operator term acting on a nested factor and on a factor inside it")]
    fn test_term_on_nested_and_inner_factor() {
        let spaces = spaces();
        let (space, d) = spaces.space.replaced(&spaces.eigenstates(3).basis, labels(3));
        let operator = factor_diag_mel!([d], |[d]| d.0 as f64).tensor(&spaces.on_n());

        operator.assemble(&Arc::new(space).select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "operator term acting on a nested factor and on a factor inside it")]
    fn test_part_on_nested_and_inner_factor() {
        let spaces = spaces();
        let (space, d) = spaces.space.replaced(&spaces.eigenstates(3).basis, labels(3));
        let operator = factor_mel!([d, spaces.n], |[d, n]| (d.bra.0 as i32 + n.ket) as f64);

        operator.assemble(&Arc::new(space).select_unblocked(|_| true));
    }
}
