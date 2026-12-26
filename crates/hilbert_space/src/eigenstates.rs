//! Eigenstates of an operator in the blocks of a [`Basis`], e.g. field-dressed states of a
//! particle, possibly truncated.

use cc_matrix_utils::faer::diagonalize;
use faer::{
    Mat,
    MatRef,
};

use crate::factor_operator::FactorOperator;
use crate::factor_space::Basis;

/// The eigenstates of an operator in every block of a basis, created by [`Basis::eigenstates`].
#[derive(Clone, Debug)]
pub struct Eigenstates<K> {
    /// The eigenstates, in ascending order of their eigenvalues in every block.
    pub basis: Basis<K>,
    /// The eigenvalue of every state of `basis`.
    pub energies: Vec<f64>,
}

impl<K: Clone> Basis<K> {
    /// Returns the eigenstates of `operator` in every block of this basis, as a basis with the
    /// same block keys.
    ///
    /// `operator` may act on any factors. It must be symmetric (only the upper triangle of its
    /// blocks is read) and conserve the block key:
    /// elements between different blocks are neither calculated nor checked.
    ///
    /// The sign of every eigenstate is fixed by making its component of largest magnitude in the
    /// states of this basis positive. Within a degenerate eigenvalue the eigenstates are not
    /// unique.
    ///
    /// # Panics
    ///
    /// Panics if a term of `operator` acts on a factor that is not in the space of this basis, or
    /// the eigendecomposition fails.
    ///
    /// # Examples
    ///
    /// Two levels split by `2` and coupled by `1`, of which the lower eigenstate is kept:
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use hilbert_space::factor_mel;
    /// use hilbert_space::factor_space::FactorSpace;
    ///
    /// let mut space = FactorSpace::new();
    /// let level = space.push_factor(vec![-1, 1]);
    /// let basis = Arc::new(space).select_unblocked(|_| true);
    /// let hamiltonian = factor_mel!([level], |[x]| if x.bra == x.ket {
    ///     x.bra as f64
    /// } else {
    ///     1.0
    /// });
    ///
    /// let lowest = basis
    ///     .eigenstates(&hamiltonian)
    ///     .truncated(|_, rank, _| rank == 0);
    ///
    /// assert_eq!(lowest.basis.len(), 1);
    /// assert!((lowest.energies[0] + f64::sqrt(2.0)).abs() < 1e-14);
    /// // operators are assembled in the eigenstates as in any basis
    /// let matrix = hamiltonian.assemble(&lowest.basis);
    /// assert!((matrix[(0, 0)] + f64::sqrt(2.0)).abs() < 1e-14);
    /// ```
    pub fn eigenstates(&self, operator: &FactorOperator) -> Eigenstates<K> {
        let mut energies = Vec::with_capacity(self.len());
        let mut states = Vec::with_capacity(self.len());
        for (block, matrix) in self.blocks().iter().zip(operator.assemble_blocks(self)) {
            let (values, vectors) = signed_eigenvectors(matrix.as_ref());

            energies.extend(values);
            states.extend(vectors.col_iter().map(|vector| {
                let terms = (block.range().zip(vector.iter()))
                    .map(|(i, &c)| (i, c))
                    .filter(|&(_, c)| c != 0.0)
                    .collect();

                self.in_product_states(terms)
            }));
        }

        Eigenstates {
            basis: self.with_combinations(states),
            energies,
        }
    }
}

impl<K> Eigenstates<K> {
    /// Returns the eigenstates for which `keep(block key, rank, energy)` is true, with ranks
    /// counted from `0` in ascending order of the energies within a block.
    ///
    /// Blocks without kept states are removed.
    #[must_use]
    pub fn truncated(mut self, mut keep: impl FnMut(&K, usize, f64) -> bool) -> Self {
        let kept: Vec<bool> = (self.basis.blocks().iter())
            .flat_map(|block| block.range().enumerate().map(move |(rank, i)| (block.key(), rank, i)))
            .map(|(key, rank, i)| keep(key, rank, self.energies[i]))
            .collect();

        let mut kept_energies = kept.iter();
        self.energies.retain(|_| kept_energies.next() == Some(&true));
        self.basis.retain(&kept);

        self
    }
}

/// Returns the eigenvalues of the symmetric `matrix` in ascending order and its eigenvectors as
/// columns, with the sign that makes the component of largest magnitude positive.
///
/// # Panics
///
/// Panics if `matrix` is empty or the eigendecomposition fails.
pub(crate) fn signed_eigenvectors(matrix: MatRef<f64>) -> (Vec<f64>, Mat<f64>) {
    let (values, vectors) = diagonalize(matrix);
    let signs: Vec<f64> = (vectors.col_iter())
        .map(|vector| {
            let largest = vector.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()));

            largest.expect("eigenvectors are never empty").signum()
        })
        .collect();

    (
        values,
        Mat::from_fn(vectors.nrows(), vectors.ncols(), |i, k| signs[k] * vectors[(i, k)]),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::factor_space::{
        FactorId,
        FactorSpace,
    };
    use crate::factor_transform::FactorTransform;
    use crate::{
        factor_diag_mel,
        factor_mel,
    };

    /// Two spins `1/2`, labelled by `2 m`, and a spectator level.
    struct Spins {
        space: Arc<FactorSpace>,
        s: FactorId<i32>,
        i: FactorId<i32>,
        level: FactorId<u32>,
    }

    fn spins() -> Spins {
        let mut space = FactorSpace::new();
        let s = space.push_factor(vec![-1, 1]);
        let i = space.push_factor(vec![-1, 1]);
        let level = space.push_factor(vec![0_u32, 1]);

        Spins {
            space: Arc::new(space),
            s,
            i,
            level,
        }
    }

    impl Spins {
        /// All states blocked by `m_s + m_i` and the level.
        fn basis(&self) -> Basis<(i32, u32)> {
            (self.space).select(|_| true, |x| ((x[self.s] + x[self.i]) / 2, x[self.level]))
        }

        /// `s · i + δ (s_z − i_z) + 10 level`, which acts on both spins together.
        fn hamiltonian(&self, delta: f64) -> FactorOperator {
            let (s, i, level) = (self.s, self.i, self.level);
            let dot = factor_mel!([s, i], |[s, i]| {
                if s.is_diagonal() && i.is_diagonal() {
                    0.25 * (s.bra * i.bra) as f64
                } else if s.bra + i.bra == s.ket + i.ket {
                    0.5
                } else {
                    0.0
                }
            });

            dot + delta * factor_diag_mel!([s, i], |[s, i]| 0.5 * (s - i) as f64)
                + factor_diag_mel!([level], |[level]| 10.0 * level as f64)
        }
    }

    /// An operator on two factors against closed forms: `|±1/2, ±1/2⟩` have the energy `1/4`, and
    /// the block of `m_s + m_i = 0` with the elements `−1/4 ± δ` and the coupling `1/2` has
    /// `−1/4 ± √(δ² + 1/4)`.
    #[test]
    fn test_eigenstates() {
        let spins = spins();
        let delta = 0.3;
        let hamiltonian = spins.hamiltonian(delta);
        let Eigenstates { basis, energies } = spins.basis().eigenstates(&hamiltonian);

        let keys: Vec<_> = basis.blocks().iter().map(|x| *x.key()).collect();
        assert_eq!(keys, [(-1, 0), (-1, 1), (0, 0), (0, 1), (1, 0), (1, 1)]);

        let splitting = delta.hypot(0.5);
        for block in basis.blocks() {
            let &(m, level) = block.key();
            let expected = if m == 0 {
                vec![-0.25 - splitting, -0.25 + splitting]
            } else {
                vec![0.25]
            };

            assert_eq!(block.len(), expected.len());
            for (i, expected) in block.range().zip(expected) {
                assert_approx_eq!(energies[i], expected + 10.0 * level as f64, 1e-14, "{:?}", block.key());
            }
        }

        // the eigenstates diagonalise the whole operator, and they are orthonormal
        let expected = Mat::from_fn(8, 8, |i, j| if i == j { energies[i] } else { 0.0 });
        assert!((hamiltonian.assemble(&basis) - expected).norm_max() < 1e-14);
        let identity = factor_diag_mel!([spins.level], |[_level]| 1.0);
        assert!((identity.assemble(&basis) - Mat::<f64>::identity(8, 8)).norm_max() < 1e-15);
    }

    /// Without the splitting the states of `m_s + m_i = 0` are the singlet and the triplet. The
    /// eigenstates of a basis of these combinations are the same as of the product states.
    #[test]
    fn test_eigenstates_of_combinations() {
        let spins = spins();
        let coupled = spins.basis().eigenstates(&spins.hamiltonian(0.0));
        let singlet = coupled.basis.blocks()[2].offset();
        assert_approx_eq!(coupled.energies[singlet], -0.75, 1e-15);
        assert_approx_eq!(coupled.energies[singlet + 1], 0.25, 1e-15);

        let hamiltonian = spins.hamiltonian(0.3);
        let expected = spins.basis().eigenstates(&hamiltonian);
        let actual = coupled.basis.eigenstates(&hamiltonian);
        for (actual, expected) in actual.energies.iter().zip(&expected.energies) {
            assert_approx_eq!(*actual, *expected, 1e-14);
        }

        // equal up to a sign, which refers to the components in different states
        let identity = factor_diag_mel!([spins.level], |[_level]| 1.0);
        let overlaps = identity.assemble_between(&actual.basis, &expected.basis);
        for i in 0..8 {
            for j in 0..8 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((overlaps[(i, j)].abs() - expected).abs() < 1e-14, "i = {i}, j = {j}");
            }
        }

        // the coefficients of a product state in both combinations are added up to one term
        assert!((0..8).all(|i| actual.basis.terms(i).count() <= 2));
    }

    /// The same states, energies and signs as the transform of a single factor.
    #[test]
    fn test_eigenstates_of_one_factor() {
        let mut space = FactorSpace::new();
        let level = space.push_factor((0..7).collect::<Vec<i32>>());
        // couples levels of equal parity
        let operator = factor_mel!([level], |[x]| match (x.bra - x.ket).abs() {
            0 => 0.7 * (x.bra * x.bra) as f64,
            2 => -1.5 + 0.1 * (x.bra + x.ket) as f64,
            _ => 0.0,
        });

        let mut energies = vec![];
        let transform = FactorTransform::eigen(
            &space,
            level,
            &operator,
            |x| x % 2,
            |_, _, energy| {
                energies.push(energy);
                Some(energies.len())
            },
        );
        let eigenstates = Arc::new(space).select(|_| true, |x| x[level] % 2).eigenstates(&operator);

        assert_eq!(eigenstates.energies, energies);
        let mut matrix = Mat::zeros(7, 7);
        for k in 0..7 {
            let terms: Vec<_> = eigenstates.basis.terms(k).collect();
            terms.iter().for_each(|(x, c)| matrix[(x.index_of(level), k)] = *c);

            let largest = terms.iter().map(|x| x.1).max_by(|a, b| a.abs().total_cmp(&b.abs()));
            assert!(largest.unwrap() > 0.0, "k = {k}");
        }
        assert_eq!(matrix, transform.to_matrix());
    }

    #[test]
    fn test_truncated() {
        let spins = spins();
        let hamiltonian = spins.hamiltonian(0.3);
        let all = spins.basis().eigenstates(&hamiltonian);

        // the lowest state of every block of level 1, which leaves out the blocks of level 0
        let mut seen = vec![];
        let truncated = all.clone().truncated(|&key, rank, energy| {
            seen.push((key, rank, energy));
            key.1 == 1 && rank == 0
        });

        let expected: Vec<_> = (all.basis.blocks().iter())
            .flat_map(|block| {
                block
                    .range()
                    .enumerate()
                    .map(|(rank, i)| (*block.key(), rank, all.energies[i]))
            })
            .collect();
        assert_eq!(seen, expected);

        let blocks: Vec<_> = truncated.basis.blocks().iter().map(|x| (*x.key(), x.range())).collect();
        assert_eq!(blocks, [((-1, 1), 0..1), ((0, 1), 1..2), ((1, 1), 2..3)]);

        let kept: Vec<usize> = [1, 3, 5].map(|block: usize| all.basis.blocks()[block].offset()).to_vec();
        for (k, &i) in kept.iter().enumerate() {
            assert_eq!(truncated.energies[k], all.energies[i]);
            let terms = |basis: &Basis<_>, i| basis.terms(i).map(|(x, c)| (x.indices().to_vec(), c)).collect::<Vec<_>>();
            assert_eq!(terms(&truncated.basis, k), terms(&all.basis, i));
        }
        assert_eq!(hamiltonian.assemble(&truncated.basis).nrows(), 3);

        let none = all.truncated(|_, _, _| false);
        assert!(none.basis.is_empty() && none.basis.blocks().is_empty() && none.energies.is_empty());
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_operator_of_another_space() {
        spins().basis().eigenstates(&spins().hamiltonian(0.0));
    }
}
