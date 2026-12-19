//! Transforms of single factors: replacing the states of one factor by orthonormal combinations
//! of them, e.g. eigenstates of an operator on that factor, possibly truncated.
//!
//! A [`FactorTransform`] holds the matrix `U` whose columns are the new states expanded in the
//! old ones, together with the labels of the new states. [`FactorSpace::transformed`] gives the
//! space with the factor replaced; every other factor keeps its key, so their [`FactorId`]s and
//! the operators acting only on them stay valid in the new space.

use std::collections::BTreeMap;

use cc_matrix_utils::faer::diagonalize;
use faer::Mat;

use crate::factor_operator::FactorOperator;
use crate::factor_space::{
    AnyFactorId,
    FactorId,
    FactorSpace,
    check_factor,
};
use crate::space::DynSubspaceElement;

/// A transform of one factor of a [`FactorSpace`] to new states with labels of type `L`.
///
/// Column `k` of [`FactorTransform::matrix`] is new state `k` expanded in the old states of the
/// factor (rows in the order of the old labels); the columns are meant to be orthonormal. Fewer
/// columns than rows truncate the factor.
#[derive(Clone, Debug)]
pub struct FactorTransform<L> {
    factor: AnyFactorId,
    matrix: Mat<f64>,
    labels: Vec<L>,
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
            matrix,
            labels,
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
    /// Returns the transformed factor.
    pub fn factor(&self) -> AnyFactorId {
        self.factor
    }

    /// Returns the matrix with the new states as columns, expanded in the old states.
    pub fn matrix(&self) -> &Mat<f64> {
        &self.matrix
    }

    /// Returns the labels of the new states, in column order.
    pub fn labels(&self) -> &[L] {
        &self.labels
    }
}

impl FactorSpace {
    /// Returns the space with the factor of `transform` replaced by its new states, and the handle
    /// of the new factor.
    ///
    /// The new factor gets a new key, so handles and operators referring to the replaced factor
    /// panic when used with the new space; every other factor keeps its key and its handles.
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

        self.replace_factor(factor.index(), transform.labels.clone())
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
        let u = transform.matrix();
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

        assert_eq!((transform.matrix().nrows(), transform.matrix().ncols()), (4, 2));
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
