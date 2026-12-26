//! Transforms of single factors: replacing the states of one factor by orthonormal combinations
//! of them, e.g. eigenstates of an operator on that factor, possibly truncated.
//!
//! A [`FactorTransform`] holds the matrix `U` whose columns are the new states expanded in the
//! old ones, together with the labels of the new states; `U` is stored densely or, for transforms
//! with few nonzero elements, as the terms of every column. [`FactorSpace::transformed`] gives the
//! space with the factor replaced; every other factor keeps its key, so their [`FactorId`]s and
//! the operators acting only on them stay valid in the new space.

use std::collections::{
    BTreeMap,
    HashMap,
};

use cc_matrix_utils::faer::diagonalize;
use faer::Mat;

use crate::factor_operator::FactorOperator;
use crate::factor_space::{
    AnyFactorId,
    FactorId,
    FactorKey,
    FactorSpace,
    check_factor,
};
use crate::space::DynSubspaceElement;

/// Largest deviation of the overlaps of new states given by their terms from `δ_kl`: far above
/// rounding errors of coefficients from closed forms (e.g. Clebsch–Gordan coefficients), far below
/// any deliberate non-orthogonality.
const ORTHONORMAL_TOLERANCE: f64 = 1e-12;

/// A transform of one factor of a [`FactorSpace`] to new states with labels of type `L`.
///
/// Column `k` of the matrix `U` ([`FactorTransform::to_matrix`]) is new state `k` expanded in the
/// old states of the factor (rows in the order of the old labels); the columns are meant to be
/// orthonormal. Fewer columns than rows truncate the factor.
///
/// The new factor gets its key when the transform is created, so the space from
/// [`FactorSpace::transformed`] and the operators from [`FactorOperator::transformed`] with the
/// same transform fit together.
#[derive(Clone, Debug)]
pub struct FactorTransform<L> {
    factor: AnyFactorId,
    new_key: FactorKey,
    matrix: TransformMatrix,
    labels: Vec<L>,
    dense_limit: Option<usize>,
}

/// A new state of a factor for [`FactorTransform::sparse`]: its label and its expansion in the
/// old states of the factor.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformedState<L> {
    pub label: L,
    /// Pairs of the index of an old state and its coefficient.
    pub terms: Vec<(usize, f64)>,
}

impl<L> TransformedState<L> {
    /// Creates the state `Σ c |i⟩` for the pairs `(i, c)` of `terms`, labelled by `label`.
    pub fn new(label: L, terms: Vec<(usize, f64)>) -> Self {
        Self { label, terms }
    }
}

/// The matrix `U` of a [`FactorTransform`].
#[derive(Clone, Debug)]
pub(crate) enum TransformMatrix {
    Dense(Mat<f64>),
    /// The terms `(old state, coefficient)` of every column; terms of the same state add up.
    Sparse {
        rows: usize,
        columns: Vec<Vec<(usize, f64)>>,
    },
}

impl TransformMatrix {
    pub(crate) fn nrows(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.nrows(),
            Self::Sparse { rows, .. } => *rows,
        }
    }

    pub(crate) fn ncols(&self) -> usize {
        match self {
            Self::Dense(matrix) => matrix.ncols(),
            Self::Sparse { columns, .. } => columns.len(),
        }
    }

    /// Returns `Σ_i U[i, k] f(i)`; for a sparse matrix `f` is called only for the terms of
    /// column `k`.
    pub(crate) fn dot_column(&self, k: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
        match self {
            Self::Dense(matrix) => (0..matrix.nrows()).map(|i| matrix[(i, k)] * f(i)).sum(),
            Self::Sparse { columns, .. } => columns[k].iter().map(|&(i, coef)| coef * f(i)).sum(),
        }
    }
}

impl<L: DynSubspaceElement + Clone> FactorTransform<L> {
    /// Creates the transform of `factor` to the states given by the columns of `matrix`, labelled
    /// by `labels`.
    ///
    /// # Panics
    ///
    /// Panics if the number of columns differs from the number of labels.
    pub fn new<T>(factor: FactorId<T>, matrix: Mat<f64>, labels: Vec<L>) -> Self {
        assert_eq!(
            matrix.ncols(),
            labels.len(),
            "transform with {} new states but {} labels",
            matrix.ncols(),
            labels.len()
        );

        Self {
            factor: factor.erase(),
            new_key: FactorKey::next(),
            matrix: TransformMatrix::Dense(matrix),
            labels,
            dense_limit: None,
        }
    }

    /// Creates the transform of `factor` to the sparse combinations `states` of its states (terms
    /// referring to them by index, terms of the same state adding up), labelled by their labels.
    ///
    /// For transforms with few nonzero elements, e.g. angular momentum coupling:
    /// [`FactorOperator::transformed`] then costs time proportional to the number of terms instead
    /// of the size of `U`. The states are checked to be orthonormal up to `1e-12`.
    ///
    /// # Panics
    ///
    /// Panics if `factor` is not a factor of `space`, a state has no terms or a term refers to a
    /// state outside the factor, or the states are not orthonormal.
    pub fn sparse<T>(space: &FactorSpace, factor: FactorId<T>, states: Vec<TransformedState<L>>) -> Self {
        let factor = factor.erase();
        check_factor(space.keys(), factor.index(), factor.key());
        let rows = space.factors()[factor.index()].size();

        let (labels, columns): (Vec<L>, Vec<_>) = states
            .into_iter()
            .map(|state| {
                assert!(!state.terms.is_empty(), "transform state without terms");
                assert!(
                    state.terms.iter().all(|&(i, _)| i < rows),
                    "transform state with a term outside the factor of {rows} states"
                );

                (state.label, state.terms)
            })
            .unzip();
        assert_orthonormal(rows, &columns);

        Self {
            factor,
            new_key: FactorKey::next(),
            matrix: TransformMatrix::Sparse { rows, columns },
            labels,
            dense_limit: None,
        }
    }

    /// Creates the transform of `factor` to the eigenstates of `operator`, an operator acting on
    /// that factor only, computed separately in every block of states with equal `block(label)`.
    ///
    /// Eigenstates are passed to `label(block key, rank, eigenvalue)`, with ranks counted from `0`
    /// in ascending order of the eigenvalues within a block; it returns the label of a kept state
    /// or `None` to drop it. New states are ordered by block key, then by rank. The operator must
    /// be symmetric (only its lower triangle is read). The sign of every eigenvector is fixed by
    /// making its component of largest magnitude positive; within a degenerate eigenvalue the
    /// eigenvectors are not unique.
    ///
    /// # Panics
    ///
    /// Panics if `factor` is not a factor of `space`, a term of `operator` acts on another factor,
    /// or the eigendecomposition fails.
    pub fn eigen<T: DynSubspaceElement, B: Ord>(
        space: &FactorSpace,
        factor: FactorId<T>,
        operator: &FactorOperator,
        mut block: impl FnMut(&T) -> B,
        mut label: impl FnMut(&B, usize, f64) -> Option<L>,
    ) -> Self {
        let matrix = operator.factor_matrix(space, factor.erase());
        let old_labels = space.factors()[factor.index()].elements();
        let size = old_labels.len();

        let mut blocks: BTreeMap<B, Vec<usize>> = BTreeMap::new();
        for (i, old) in old_labels.iter().enumerate() {
            blocks.entry(block(factor.cast_ref(old))).or_default().push(i);
        }

        let mut columns: Vec<Vec<f64>> = Vec::new();
        let mut labels = Vec::new();
        for (key, positions) in &blocks {
            let block_matrix = Mat::from_fn(positions.len(), positions.len(), |a, b| matrix[(positions[a], positions[b])]);
            let (values, vectors) = diagonalize(block_matrix.as_ref());

            for (rank, &value) in values.iter().enumerate() {
                let Some(new_label) = label(key, rank, value) else {
                    continue;
                };

                let vector = vectors.col(rank);
                let largest = (0..positions.len())
                    .max_by(|&a, &b| vector[a].abs().total_cmp(&vector[b].abs()))
                    .expect("blocks are never empty");
                let sign = vector[largest].signum();

                let mut column = vec![0.0; size];
                for (a, &position) in positions.iter().enumerate() {
                    column[position] = sign * vector[a];
                }
                columns.push(column);
                labels.push(new_label);
            }
        }

        let matrix = Mat::from_fn(size, columns.len(), |i, k| columns[k][i]);
        Self::new(factor, matrix, labels)
    }
}

impl<L> FactorTransform<L> {
    /// Sets the largest number of product states of a dense operator part acting on several
    /// factors that [`FactorOperator::transformed`] may create; without a limit it creates parts
    /// of any size.
    ///
    /// A term acting on the transformed factor together with other factors becomes a dense matrix
    /// on the product of all of them, whose size grows quickly with the number of factors.
    #[must_use]
    pub fn with_dense_limit(mut self, max_states: usize) -> Self {
        self.dense_limit = Some(max_states);
        self
    }

    /// Returns the transformed factor.
    pub fn factor(&self) -> AnyFactorId {
        self.factor
    }

    /// Returns the matrix `U` with the new states as columns, expanded in the old states, as a
    /// dense matrix.
    pub fn to_matrix(&self) -> Mat<f64> {
        match &self.matrix {
            TransformMatrix::Dense(matrix) => matrix.clone(),
            TransformMatrix::Sparse { rows, columns } => {
                let mut matrix = Mat::zeros(*rows, columns.len());
                for (k, column) in columns.iter().enumerate() {
                    for &(i, coef) in column {
                        matrix[(i, k)] += coef;
                    }
                }

                matrix
            }
        }
    }

    pub(crate) fn matrix(&self) -> &TransformMatrix {
        &self.matrix
    }

    /// Returns the labels of the new states, in column order.
    pub fn labels(&self) -> &[L] {
        &self.labels
    }

    pub(crate) fn new_key(&self) -> FactorKey {
        self.new_key
    }

    pub(crate) fn dense_limit(&self) -> Option<usize> {
        self.dense_limit
    }
}

impl FactorSpace {
    /// Returns the space with the factor of `transform` replaced by its new states, and the handle
    /// of the new factor.
    ///
    /// The new factor gets the key of the transform, so handles and operators referring to the
    /// replaced factor panic when used with the new space; every other factor keeps its key and
    /// its handles.
    ///
    /// # Panics
    ///
    /// Panics if the transformed factor is not a factor of this space, or the transform has a
    /// different number of rows than the factor has states.
    pub fn transformed<L: DynSubspaceElement + Clone>(&self, transform: &FactorTransform<L>) -> (FactorSpace, FactorId<L>) {
        let factor = transform.factor;
        check_factor(self.keys(), factor.index(), factor.key());

        let size = self.factors()[factor.index()].size();
        assert_eq!(
            transform.matrix.nrows(),
            size,
            "transform with {} rows of a factor of {size} states",
            transform.matrix.nrows()
        );

        self.replace_factor(factor.index(), transform.labels.clone(), transform.new_key)
    }
}

/// Asserts that the sparse `columns` of a matrix with `rows` rows are orthonormal up to
/// [`ORTHONORMAL_TOLERANCE`], computing only the overlaps of columns with a common row.
pub(crate) fn assert_orthonormal(rows: usize, columns: &[Vec<(usize, f64)>]) {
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
    use std::sync::Arc;

    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::{
        factor_diag_mel,
        factor_mel,
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Spin(i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Level(i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Dressed {
        parity: i32,
        rank: usize,
    }

    fn space() -> (FactorSpace, FactorId<Spin>, FactorId<Level>) {
        let mut space = FactorSpace::new();
        let spin = space.push_factor(vec![Spin(-1), Spin(1)]);
        let level = space.push_factor((0..4).map(Level).collect());

        (space, spin, level)
    }

    /// Couples levels of equal parity: even block `[[1, 0.5], [0.5, 2]]` (levels 0, 2), odd block
    /// `diag(3, -1)` (levels 1, 3).
    fn level_operator(level: FactorId<Level>) -> FactorOperator {
        factor_mel!([level], |[n]| match (n.bra.0, n.ket.0) {
            (0, 0) => 1.0,
            (2, 2) => 2.0,
            (0, 2) | (2, 0) => 0.5,
            (1, 1) => 3.0,
            (3, 3) => -1.0,
            _ => 0.0,
        })
    }

    #[test]
    fn test_eigen() {
        let (space, _, level) = space();
        let operator = level_operator(level);

        let mut energies = vec![];
        let transform = FactorTransform::eigen(
            &space,
            level,
            &operator,
            |n| n.0 % 2,
            |&parity, rank, energy| {
                energies.push(energy);
                Some(Dressed { parity, rank })
            },
        );

        // closed form: even block 3/2 ± sqrt(1/2), odd block -1 and 3; blocks in key order
        let expected = [1.5 - 0.5_f64.sqrt(), 1.5 + 0.5_f64.sqrt(), -1.0, 3.0];
        assert_approx_eq!(iter => energies, expected, 1e-14);
        let parities: Vec<(i32, usize)> = transform.labels().iter().map(|d| (d.parity, d.rank)).collect();
        assert_eq!(parities, [(0, 0), (0, 1), (1, 0), (1, 1)]);

        // orthonormal columns that diagonalise the operator, each within its block
        let u = &transform.to_matrix();
        let identity = u.transpose() * u;
        let diagonal = u.transpose() * operator.factor_matrix(&space, level.erase()) * u;
        for i in 0..4 {
            for j in 0..4 {
                let delta = if i == j { 1.0 } else { 0.0 };
                assert_approx_eq!(identity[(i, j)], delta, 1e-14, "i = {i}, j = {j}");
                assert_approx_eq!(diagonal[(i, j)], delta * expected[i], 1e-14, "i = {i}, j = {j}");
            }
        }
        for (k, label) in transform.labels().iter().enumerate() {
            for i in 0..4 {
                if i as i32 % 2 != label.parity {
                    assert_eq!(u[(i, k)], 0.0, "i = {i}, k = {k}");
                }
            }
        }

        // sign convention: the largest component of every eigenvector is positive
        assert_eq!((u[(3, 2)], u[(1, 3)]), (1.0, 1.0));
        assert!(u[(0, 0)] > 0.0 && u[(2, 1)] > 0.0);
    }

    #[test]
    fn test_eigen_truncated() {
        let (space, _, level) = space();

        let transform = FactorTransform::eigen(
            &space,
            level,
            &level_operator(level),
            |n| n.0 % 2,
            |&parity, rank, _| (rank == 0).then_some(Dressed { parity, rank }),
        );

        let u = transform.to_matrix();
        assert_eq!((u.nrows(), u.ncols()), (4, 2));
        assert_eq!(
            transform.labels(),
            [Dressed { parity: 0, rank: 0 }, Dressed { parity: 1, rank: 0 }]
        );
    }

    #[test]
    fn test_transformed_space() {
        let (space, spin, level) = space();
        let transform = FactorTransform::eigen(
            &space,
            level,
            &level_operator(level),
            |n| n.0 % 2,
            |&parity, rank, _| (rank == 0).then_some(Dressed { parity, rank }),
        );

        let (new_space, dressed) = space.transformed(&transform);
        let new_space = Arc::new(new_space);
        assert_eq!(new_space.size(), 2 * 2);
        assert_eq!(dressed.index(), level.index());

        // the untouched factor keeps its handle and the operators acting on it
        let basis = new_space.select_unblocked(|s| s[spin].0 == 1);
        assert_eq!(basis.len(), 2);
        assert_eq!(basis[(1, dressed)], Dressed { parity: 1, rank: 0 });

        let zeeman = factor_diag_mel!([spin], |[s]| s.0 as f64);
        let matrix = zeeman.assemble(&new_space.select_unblocked(|_| true));
        let diagonal: Vec<f64> = (0..4).map(|i| matrix[(i, i)]).collect();
        assert_eq!(diagonal, [-1.0, 1.0, -1.0, 1.0]);
    }

    /// Sum of a symbolic term on the level, a symbolic and a diagonal term on both factors, and a
    /// tensor product, all with distinct asymmetric elements.
    fn mixed_operator(spin: FactorId<Spin>, level: FactorId<Level>) -> FactorOperator {
        let coupling = factor_mel!([spin, level], |[s, n]| {
            (10 * s.bra.0 + 3 * s.ket.0 + 7 * n.bra.0 - 2 * n.ket.0) as f64
        });
        let energy = factor_diag_mel!([spin, level], |[s, n]| (s.0 * n.0 + 1) as f64);
        let flip = factor_mel!([spin], |[s]| if s.bra != s.ket { 1.0 } else { 0.5 });

        level_operator(level) + coupling + 0.5 * energy + flip.tensor(&level_operator(level))
    }

    /// Orthonormal columns without block structure or symmetry, so that index and transposition
    /// errors show up: the first `cols` eigenvectors of a generic symmetric matrix.
    fn generic_isometry(rows: usize, cols: usize) -> Mat<f64> {
        let symmetric = Mat::from_fn(rows, rows, |i, j| ((3 * (i + j) + i * j) % 7) as f64 / 7.0 - 0.3);
        let (_, vectors) = diagonalize(symmetric.as_ref());

        vectors.subcols(0, cols).to_owned()
    }

    /// Transform of the full basis (spin fastest) by `u_spin` on the spin and `u_level` on the
    /// level.
    fn product_transform(u_spin: &Mat<f64>, u_level: &Mat<f64>) -> Mat<f64> {
        let (spins, new_spins) = (u_spin.nrows(), u_spin.ncols());

        Mat::from_fn(spins * u_level.nrows(), new_spins * u_level.ncols(), |row, col| {
            u_spin[(row % spins, col % new_spins)] * u_level[(row / spins, col / new_spins)]
        })
    }

    /// Asserts equality up to rounding relative to the largest element: entries that cancel to
    /// zero keep absolute errors of the size of the others.
    fn assert_matrix_eq(actual: &Mat<f64>, expected: &Mat<f64>) {
        assert_eq!((actual.nrows(), actual.ncols()), (expected.nrows(), expected.ncols()));
        let error = (actual - expected).norm_max();
        let scale = expected.norm_max();

        assert!(error <= 1e-14 * scale, "error {error:e} for elements up to {scale:e}");
    }

    #[test]
    fn test_transformed_operator() {
        let (space, spin, level) = space();
        let space = Arc::new(space);
        let operator = mixed_operator(spin, level);
        let full = operator.assemble(&space.select_unblocked(|_| true));

        let eigen = FactorTransform::eigen(&space, level, &level_operator(level), |_| 0, |_, rank, _| Some(rank));
        let truncated = FactorTransform::new(level, generic_isometry(4, 3), vec![0, 1, 2]);

        for transform in [eigen, truncated] {
            let (new_space, _) = space.transformed(&transform);
            let new_space = Arc::new(new_space);

            let t = product_transform(&Mat::identity(2, 2), &transform.to_matrix());
            let expected = t.transpose() * &full * &t;
            let actual = operator
                .transformed(&space, &transform)
                .assemble(&new_space.select_unblocked(|_| true));

            assert_matrix_eq(&actual, &expected);
        }

        // the first factor of a part, with stride 1
        let transform = FactorTransform::new(spin, generic_isometry(2, 2), vec![0, 1]);
        let (new_space, _) = space.transformed(&transform);

        let t = product_transform(&transform.to_matrix(), &Mat::identity(4, 4));
        let expected = t.transpose() * &full * &t;
        let actual = operator
            .transformed(&space, &transform)
            .assemble(&Arc::new(new_space).select_unblocked(|_| true));

        assert_matrix_eq(&actual, &expected);
    }

    #[test]
    fn test_chained_transforms() {
        let (space, spin, level) = space();
        let space = Arc::new(space);
        let operator = mixed_operator(spin, level);
        let full = operator.assemble(&space.select_unblocked(|_| true));

        let first = FactorTransform::new(level, generic_isometry(4, 3), vec![0, 1, 2]);
        let (first_space, _) = space.transformed(&first);
        let second = FactorTransform::new(spin, generic_isometry(2, 2), vec![0, 1]);
        let (second_space, _) = first_space.transformed(&second);

        // the second transform acts on the dense parts created by the first
        let transformed = operator.transformed(&space, &first).transformed(&first_space, &second);
        let t = product_transform(&Mat::identity(2, 2), &first.to_matrix())
            * product_transform(&second.to_matrix(), &Mat::identity(3, 3));
        let expected = t.transpose() * &full * &t;

        assert_matrix_eq(
            &transformed.assemble(&Arc::new(second_space).select_unblocked(|_| true)),
            &expected,
        );
    }

    #[test]
    fn test_sparse_transform() {
        let (space, spin, level) = space();
        let space = Arc::new(space);
        let operator = mixed_operator(spin, level);
        let full = operator.assemble(&space.select_unblocked(|_| true));

        // levels 0 and 3 rotated, level 2 with a sign, level 1 dropped
        let level_transform = FactorTransform::sparse(
            &space,
            level,
            vec![
                TransformedState::new(0, vec![(0, 0.6), (3, 0.8)]),
                TransformedState::new(1, vec![(2, -1.0)]),
                TransformedState::new(2, vec![(3, 0.6), (0, -0.8)]),
            ],
        );
        let u_level = Mat::from_fn(4, 3, |i, k| match (i, k) {
            (0, 0) | (3, 2) => 0.6,
            (3, 0) => 0.8,
            (0, 2) => -0.8,
            (2, 1) => -1.0,
            _ => 0.0,
        });
        assert_eq!(level_transform.to_matrix(), u_level);

        // the first factor of a part, with stride 1
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let spin_transform = FactorTransform::sparse(
            &space,
            spin,
            vec![
                TransformedState::new(0, vec![(0, r), (1, r)]),
                TransformedState::new(1, vec![(0, r), (1, -r)]),
            ],
        );
        let u_spin = Mat::from_fn(2, 2, |i, k| if (i, k) == (1, 1) { -r } else { r });
        assert_eq!(spin_transform.to_matrix(), u_spin);

        for (transform, t) in [
            (level_transform, product_transform(&Mat::identity(2, 2), &u_level)),
            (spin_transform, product_transform(&u_spin, &Mat::identity(4, 4))),
        ] {
            let (new_space, _) = space.transformed(&transform);
            let expected = t.transpose() * &full * &t;
            let actual = operator
                .transformed(&space, &transform)
                .assemble(&Arc::new(new_space).select_unblocked(|_| true));

            assert_matrix_eq(&actual, &expected);
        }
    }

    #[test]
    fn test_sparse_duplicate_terms() {
        let (space, _, level) = space();
        let states = (0..4).map(|n| TransformedState::new(n, vec![(n, 0.5), (n, 0.5)])).collect();

        let transform = FactorTransform::sparse(&space, level, states);
        assert_eq!(transform.to_matrix(), Mat::<f64>::identity(4, 4));
    }

    #[test]
    #[should_panic(expected = "state 0 with squared norm 0.25")]
    fn test_sparse_not_normalised() {
        let (space, _, level) = space();

        FactorTransform::sparse(&space, level, vec![TransformedState::new(0, vec![(0, 0.5)])]);
    }

    #[test]
    #[should_panic(expected = "states 0 and 1 with overlap 0.6")]
    fn test_sparse_not_orthogonal() {
        let (space, _, level) = space();
        let states = vec![
            TransformedState::new(0, vec![(0, 1.0)]),
            TransformedState::new(1, vec![(0, 0.6), (1, 0.8)]),
        ];

        FactorTransform::sparse(&space, level, states);
    }

    #[test]
    #[should_panic(expected = "transform state with a term outside the factor of 4 states")]
    fn test_sparse_term_outside_factor() {
        let (space, _, level) = space();

        FactorTransform::sparse(&space, level, vec![TransformedState::new(0, vec![(4, 1.0)])]);
    }

    #[test]
    #[should_panic(expected = "transform state without terms")]
    fn test_sparse_state_without_terms() {
        let (space, _, level) = space();

        FactorTransform::sparse(&space, level, vec![TransformedState::new(0, vec![])]);
    }

    #[test]
    fn test_eigen_of_basis_factor() {
        // two spins 1/2 (labels 2 m) coupled to singlet and triplet by s·i on a factor made of
        // their product basis
        let mut inner = FactorSpace::new();
        let s = inner.push_factor(vec![-1, 1]);
        let i = inner.push_factor(vec![-1, 1]);
        let pairs = Arc::new(inner).select_unblocked(|_| true);

        let mut outer = FactorSpace::new();
        let pair = outer.push_basis(&pairs);
        let level = outer.push_factor((0..2).map(Level).collect());

        // s·i = s_z i_z + (s_+ i_- + s_- i_+) / 2
        let s_dot_i = factor_mel!([s, i], |[s, i]| {
            if s.bra == s.ket && i.bra == i.ket {
                (s.bra * i.bra) as f64 / 4.0
            } else if s.bra - s.ket == i.ket - i.bra {
                0.5
            } else {
                0.0
            }
        })
        .lifted(&outer, pair);

        let mut energies = vec![];
        let transform = FactorTransform::eigen(
            &outer,
            pair,
            &s_dot_i,
            |p| p[s] + p[i],
            |&m, _, energy| {
                energies.push(energy);
                Some(m)
            },
        );
        assert_approx_eq!(iter => energies, [0.25, -0.75, 0.25, 0.25], 1e-14);
        assert_eq!(transform.labels(), [-2, 0, 0, 2]);

        // the other factor keeps its handle in the coupled space
        let (coupled, total_m) = outer.transformed(&transform);
        let basis = Arc::new(coupled).select_unblocked(|p| p[level].0 == 1);
        assert_eq!(basis[(1, total_m)], 0);
    }

    #[test]
    #[should_panic(expected = "dense part of 8 states exceeds the limit of 3")]
    fn test_dense_limit() {
        let (space, spin, level) = space();
        let transform = FactorTransform::new(level, Mat::identity(4, 4), (0..4).collect::<Vec<usize>>()).with_dense_limit(3);

        // parts on the transformed factor alone are not limited
        level_operator(level).transformed(&space, &transform);
        factor_diag_mel!([spin, level], |[s, n]| (s.0 * n.0) as f64).transformed(&space, &transform);
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_transformed_operator_in_old_space() {
        let (space, _, level) = space();
        let transform = FactorTransform::new(level, Mat::identity(4, 4), (0..4).collect::<Vec<usize>>());

        let transformed = level_operator(level).transformed(&space, &transform);
        transformed.assemble(&Arc::new(space).select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_replaced_factor_handle() {
        let (space, _, level) = space();
        let transform = FactorTransform::new(level, Mat::identity(4, 4), (0..4).collect::<Vec<usize>>());

        let (new_space, _) = space.transformed(&transform);
        Arc::new(new_space).select_unblocked(|s| s[level].0 == 0);
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_operator_on_replaced_factor() {
        let (space, _, level) = space();
        let transform = FactorTransform::new(level, Mat::identity(4, 4), (0..4).collect::<Vec<usize>>());

        let (new_space, _) = space.transformed(&transform);
        level_operator(level).assemble(&Arc::new(new_space).select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "operator term acting on other factors than factor 1")]
    fn test_eigen_operator_on_other_factor() {
        let (space, spin, level) = space();
        let operator = level_operator(level) + factor_diag_mel!([spin], |[s]| s.0 as f64);

        FactorTransform::eigen(&space, level, &operator, |_| 0, |_, rank, _| Some(rank));
    }

    #[test]
    #[should_panic(expected = "transform with 3 rows of a factor of 4 states")]
    fn test_transform_wrong_rows() {
        let (space, _, level) = space();
        let transform = FactorTransform::new(level, Mat::identity(3, 3), vec![0, 1, 2]);

        space.transformed(&transform);
    }

    #[test]
    #[should_panic(expected = "transform with 4 new states but 3 labels")]
    fn test_transform_label_count() {
        let (_, _, level) = space();

        FactorTransform::new(level, Mat::identity(4, 4), vec![0, 1, 2]);
    }
}
