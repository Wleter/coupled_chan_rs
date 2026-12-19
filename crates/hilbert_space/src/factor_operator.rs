//! Operators on a [`FactorSpace`] given as sums of terms acting on groups of factors.
//!
//! A [`FactorOperator`] is `Σ_t c_t A_t ⊗ I`: each term acts on a group of factors with matrix
//! elements given by a function of their labels, and as the identity on all other factors. It is
//! independent of any basis; [`FactorOperator::assemble`] and the related methods build its
//! matrix in a [`Basis`] of the space (or between two bases of it). The [`factor_mel!`] and
//! [`factor_diag_mel!`] macros create one-term operators with typed labels.
//!
//! [`factor_mel!`]: crate::factor_mel
//! [`factor_diag_mel!`]: crate::factor_diag_mel

use std::collections::HashMap;
use std::fmt;
use std::ops::{
    Add,
    AddAssign,
    Mul,
};
use std::sync::Arc;

use faer::Mat;

use crate::factor_space::{
    AnyFactorId,
    Basis,
    FactorKey,
    FactorSpace,
    check_factor,
};
use crate::matrix_elements::spectator_keys;
use crate::operator::Braket;
use crate::space::{
    BasisElementIndices,
    SubspaceElement,
};

type LabelMel = dyn Fn(&[Braket<&SubspaceElement>]) -> f64 + Send + Sync;

#[derive(Clone)]
struct Term {
    /// Factor indices the term acts on, in the order its element function receives them.
    acting: Vec<usize>,
    /// Keys of the acting factors, checked against the space at assembly.
    keys: Vec<FactorKey>,
    /// Whether the term is diagonal on the acting factors too, so that only identical states
    /// are coupled and the element function is never evaluated off the diagonal.
    diagonal: bool,
    coef: f64,
    mel: Arc<LabelMel>,
}

/// An operator on a [`FactorSpace`]: a sum of terms, each acting on a group of factors and as the
/// identity on the others.
///
/// Matrix entry `(i, j)` of an assembled operator is `⟨i|O|j⟩` (bra = row, ket = column).
/// Hermiticity is not enforced.
#[derive(Clone, Default)]
pub struct FactorOperator {
    terms: Vec<Term>,
}

impl fmt::Debug for FactorOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        for term in &self.terms {
            list.entry(&format_args!(
                "{} * {}{:?}",
                term.coef,
                if term.diagonal { "diag" } else { "" },
                term.acting
            ));
        }

        list.finish()
    }
}

impl FactorOperator {
    /// Creates the zero operator (no terms).
    pub fn zero() -> Self {
        Self::default()
    }

    /// Creates a one-term operator acting on the factors `acting` with matrix elements
    /// `mel(brakets)`, where `brakets[k]` holds the bra and ket labels of factor `acting[k]`.
    ///
    /// Usually called through [`factor_mel!`](crate::factor_mel), which casts the labels.
    ///
    /// # Panics
    ///
    /// Panics if `acting` is empty or lists a factor position twice.
    pub fn from_mel<const N: usize>(
        acting: [AnyFactorId; N],
        mel: impl Fn([Braket<&SubspaceElement>; N]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::single(&acting, false, move |brakets| mel(as_array(brakets)))
    }

    /// Creates a one-term operator diagonal in the product states with diagonal elements
    /// `mel(labels)`, where `labels[k]` is the label of factor `acting[k]`.
    ///
    /// Usually called through [`factor_diag_mel!`](crate::factor_diag_mel), which casts the
    /// labels.
    ///
    /// # Panics
    ///
    /// Panics if `acting` is empty or lists a factor position twice.
    pub fn from_diag_mel<const N: usize>(
        acting: [AnyFactorId; N],
        mel: impl Fn([&SubspaceElement; N]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::single(&acting, true, move |brakets| mel(as_array(brakets).map(|b| b.bra)))
    }

    fn single(
        acting: &[AnyFactorId],
        diagonal: bool,
        mel: impl Fn(&[Braket<&SubspaceElement>]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        assert!(!acting.is_empty(), "an operator term acts on at least one factor");
        let keys = acting.iter().map(|id| id.key()).collect();
        let acting: Vec<usize> = acting.iter().map(|id| id.index()).collect();
        assert!(
            acting.iter().enumerate().all(|(k, f)| !acting[..k].contains(f)),
            "operator term acting on a factor twice"
        );

        Self {
            terms: vec![Term {
                acting,
                keys,
                diagonal,
                coef: 1.0,
                mel: Arc::new(mel),
            }],
        }
    }

    /// Returns the matrix of the operator in `basis`, including elements between different
    /// blocks.
    ///
    /// # Panics
    ///
    /// Panics if a term acts on a factor that is not in the basis's space (another space, or a
    /// factor replaced by a transform).
    pub fn assemble<K>(&self, basis: &Basis<K>) -> Mat<f64> {
        let elements: Vec<&BasisElementIndices> = basis.elements().collect();

        let mut matrix = Mat::zeros(elements.len(), elements.len());
        self.add_elements(basis.space(), &elements, &elements, &mut matrix);

        matrix
    }

    /// Returns the diagonal blocks of the matrix of the operator in `basis`, one per block of the
    /// basis in the same order.
    ///
    /// Elements between different blocks are not computed; use it for operators that conserve
    /// the block key.
    ///
    /// # Panics
    ///
    /// Panics if a term acts on a factor that is not in the basis's space.
    pub fn assemble_blocks<K>(&self, basis: &Basis<K>) -> Vec<Mat<f64>> {
        basis
            .blocks()
            .iter()
            .map(|block| {
                let elements: Vec<&BasisElementIndices> = block.elements().iter().collect();

                let mut matrix = Mat::zeros(elements.len(), elements.len());
                self.add_elements(basis.space(), &elements, &elements, &mut matrix);

                matrix
            })
            .collect()
    }

    /// Returns the matrix of the operator with rows in `bra` and columns in `ket`, two bases of
    /// the same factor space.
    ///
    /// # Panics
    ///
    /// Panics if the bases belong to spaces with different factors, or a term acts on a factor
    /// that is not in their space.
    pub fn assemble_between<K, L>(&self, bra: &Basis<K>, ket: &Basis<L>) -> Mat<f64> {
        assert!(
            bra.space().keys() == ket.space().keys(),
            "bra and ket bases of different factor spaces"
        );
        let rows: Vec<&BasisElementIndices> = bra.elements().collect();
        let cols: Vec<&BasisElementIndices> = ket.elements().collect();

        let mut matrix = Mat::zeros(rows.len(), cols.len());
        self.add_elements(bra.space(), &rows, &cols, &mut matrix);

        matrix
    }

    /// Returns the matrix of the operator on the states of factor `factor` of `space` alone, in
    /// the order of the factor's labels.
    ///
    /// # Panics
    ///
    /// Panics if `factor` is not a factor of `space`, or a term acts on any other factor.
    pub fn factor_matrix(&self, space: &FactorSpace, factor: AnyFactorId) -> Mat<f64> {
        check_factor(space.keys(), factor.index(), factor.key());
        assert!(
            self.terms.iter().all(|t| t.acting == [factor.index()]),
            "operator term acting on other factors than factor {}",
            factor.index()
        );

        // the other factors are spectators of every term, so fixing them at state 0 gives the
        // matrix on the factor alone
        let factors_len = space.factors().len();
        let states: Vec<BasisElementIndices> = (0..space.factors()[factor.index()].size())
            .map(|i| {
                let mut indices = vec![0; factors_len];
                indices[factor.index()] = i;

                BasisElementIndices::new(indices)
            })
            .collect();
        let states: Vec<&BasisElementIndices> = states.iter().collect();

        let mut matrix = Mat::zeros(states.len(), states.len());
        self.add_elements(space, &states, &states, &mut matrix);

        matrix
    }

    /// Adds the elements between the states `rows` (bra) and `cols` (ket) of `space` to `matrix`.
    ///
    /// Per term, the column states are grouped by their key on the factors the term does not act
    /// on (all factors for diagonal terms), and each row is evaluated only against the columns of
    /// its group: other pairs differ on a factor where the term is the identity.
    fn add_elements(
        &self,
        space: &FactorSpace,
        rows: &[&BasisElementIndices],
        cols: &[&BasisElementIndices],
        matrix: &mut Mat<f64>,
    ) {
        let factors = space.factors();
        let label = |indices: &BasisElementIndices, factor: usize| &factors[factor].elements()[indices[factor]];

        for term in &self.terms {
            for (&factor, &key) in term.acting.iter().zip(&term.keys) {
                check_factor(space.keys(), factor, key);
            }

            let acting: &[usize] = if term.diagonal { &[] } else { &term.acting };
            let row_keys = spectator_keys(factors, rows.iter().copied(), acting);
            let col_keys = spectator_keys(factors, cols.iter().copied(), acting);

            let mut col_groups: HashMap<usize, Vec<usize>> = HashMap::new();
            for (j, key) in col_keys.into_iter().enumerate() {
                col_groups.entry(key).or_default().push(j);
            }

            let mut brakets = Vec::with_capacity(term.acting.len());
            for (i, key) in row_keys.iter().enumerate() {
                let Some(group) = col_groups.get(key) else {
                    continue;
                };

                for &j in group {
                    brakets.clear();
                    brakets.extend(
                        (term.acting.iter()).map(|&factor| Braket::new(label(rows[i], factor), label(cols[j], factor))),
                    );

                    matrix[(i, j)] += term.coef * (term.mel)(&brakets);
                }
            }
        }
    }
}

/// Converts the brakets of a term back to the array its element function was created with.
fn as_array<'a, const N: usize>(brakets: &[Braket<&'a SubspaceElement>]) -> [Braket<&'a SubspaceElement>; N] {
    brakets.try_into().expect("one braket per acting factor")
}

impl AddAssign for FactorOperator {
    fn add_assign(&mut self, rhs: Self) {
        self.terms.extend(rhs.terms);
    }
}

impl Add for FactorOperator {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl Mul<f64> for FactorOperator {
    type Output = Self;

    fn mul(mut self, rhs: f64) -> Self {
        self.terms.iter_mut().for_each(|t| t.coef *= rhs);
        self
    }
}

impl Mul<FactorOperator> for f64 {
    type Output = FactorOperator;

    fn mul(self, rhs: FactorOperator) -> FactorOperator {
        rhs * self
    }
}

/// Creates a one-term [`FactorOperator`] from matrix elements of typed labels.
///
/// `factor_mel!([id_1, id_2, ...], |[x_1, x_2, ...]| body)` acts on the factors of the
/// [`FactorId`](crate::factor_space::FactorId)s `id_k`; in `body`, `x_k` is a
/// [`Braket`] of copies of the bra and ket labels of factor `id_k`. Spectator factors are handled
/// by the operator (identity), so `body` gives the element on the acting factors only. The
/// handles are read before `body`, so `x_k` may have the same name as `id_k`.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use hilbert_space::factor_mel;
/// use hilbert_space::factor_space::FactorSpace;
///
/// let mut space = FactorSpace::new();
/// let spin = space.push_factor(vec![-1, 1]);
/// let level = space.push_factor(vec![0_u32, 1]);
/// let space = Arc::new(space);
///
/// // flips the spin, identity on the level
/// let flip = factor_mel!([spin], |[s]| if s.bra != s.ket { 1.0 } else { 0.0 });
/// let matrix = flip.assemble(&space.select_unblocked(|_| true));
///
/// // states (first factor fastest): |-1, 0>, |1, 0>, |-1, 1>, |1, 1>
/// assert_eq!(matrix[(0, 1)], 1.0);
/// assert_eq!(matrix[(0, 3)], 0.0);
/// ```
#[macro_export]
macro_rules! factor_mel {
    ([$($id:expr),+ $(,)?], |[$($arg:ident),+ $(,)?]| $body:expr) => {
        $crate::factor_operator::FactorOperator::from_mel([$($id.erase()),+], {
            // one cast per acting factor, created outside `body` so the handles cannot be
            // shadowed by the argument names
            let casts = ($({
                let id = $id;
                move |b: $crate::operator::Braket<&$crate::space::SubspaceElement>| $crate::operator::Braket {
                    bra: id.cast(b.bra),
                    ket: id.cast(b.ket),
                }
            },)+);

            move |brakets| {
                let ($($arg,)+) = casts;
                let mut brakets = ::std::iter::IntoIterator::into_iter(brakets);
                $(
                    let $arg = $arg(brakets.next().expect("one braket per acting factor"));
                )+

                $body
            }
        })
    };
}

/// Creates a one-term diagonal [`FactorOperator`] from diagonal elements of typed labels.
///
/// `factor_diag_mel!([id_1, id_2, ...], |[x_1, x_2, ...]| body)`: in `body`, `x_k` is a copy of
/// the label of factor `id_k` (which may have the same name); elements between different product
/// states are zero.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use hilbert_space::factor_diag_mel;
/// use hilbert_space::factor_space::FactorSpace;
///
/// let mut space = FactorSpace::new();
/// let level = space.push_factor(vec![0_u32, 1, 2]);
/// let space = Arc::new(space);
///
/// let energy = factor_diag_mel!([level], |[n]| n as f64 + 0.5);
/// let matrix = energy.assemble(&space.select_unblocked(|_| true));
///
/// assert_eq!(matrix[(2, 2)], 2.5);
/// assert_eq!(matrix[(1, 2)], 0.0);
/// ```
#[macro_export]
macro_rules! factor_diag_mel {
    ([$($id:expr),+ $(,)?], |[$($arg:ident),+ $(,)?]| $body:expr) => {
        $crate::factor_operator::FactorOperator::from_diag_mel([$($id.erase()),+], {
            // see `factor_mel!`
            let casts = ($({
                let id = $id;
                move |label: &$crate::space::SubspaceElement| id.cast(label)
            },)+);

            move |labels| {
                let ($($arg,)+) = casts;
                let mut labels = ::std::iter::IntoIterator::into_iter(labels);
                $(
                    let $arg = $arg(labels.next().expect("one label per acting factor"));
                )+

                $body
            }
        })
    };
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::factor_space::FactorId;
    use crate::space::{
        BasisElements,
        BasisId,
        SpaceBasis,
        SubspaceBasisOf,
    };
    use crate::{
        operator_diag_mel,
        operator_mel,
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ElectronSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct NuclearSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Vibrational(i32);

    const ELECTRON: [ElectronSpin; 3] = [ElectronSpin(2, -2), ElectronSpin(2, 0), ElectronSpin(2, 2)];
    const NUCLEAR: [NuclearSpin; 2] = [NuclearSpin(1, -1), NuclearSpin(1, 1)];
    const VIBRATIONAL: [Vibrational; 3] = [Vibrational(0), Vibrational(1), Vibrational(2)];

    type Ids = (FactorId<ElectronSpin>, FactorId<NuclearSpin>, FactorId<Vibrational>);
    type OldIds = (BasisId<ElectronSpin>, BasisId<NuclearSpin>, BasisId<Vibrational>);

    /// The same factors as a new `FactorSpace` and as an old `SpaceBasis` (the reference).
    fn spaces() -> (Arc<FactorSpace>, Ids, SpaceBasis, OldIds) {
        let mut space = FactorSpace::new();
        let ids = (
            space.push_factor(ELECTRON.to_vec()),
            space.push_factor(NUCLEAR.to_vec()),
            space.push_factor(VIBRATIONAL.to_vec()),
        );

        let mut old = SpaceBasis::default();
        let old_ids = (
            old.push_subspace(SubspaceBasisOf::new(ELECTRON.to_vec())),
            old.push_subspace(SubspaceBasisOf::new(NUCLEAR.to_vec())),
            old.push_subspace(SubspaceBasisOf::new(VIBRATIONAL.to_vec())),
        );

        (Arc::new(space), ids, old, old_ids)
    }

    /// Distinct, asymmetric value for every pair of electron and vibrational brakets.
    fn coupling(e: Braket<ElectronSpin>, vib: Braket<Vibrational>) -> f64 {
        (1000 * e.bra.1 + 100 * e.ket.1 + 10 * vib.bra.0 + vib.ket.0) as f64
    }

    fn level(n: NuclearSpin, vib: Vibrational) -> f64 {
        (10 * n.1 + vib.0) as f64 + 0.5
    }

    fn odd_projection(m_e: i32, m_n: i32) -> bool {
        (m_e / 2 + m_n).rem_euclid(2) == 1
    }

    fn old_coupling(elements: &BasisElements, (e, _, vib): OldIds) -> Mat<f64> {
        // the old macro needs argument names distinct from the handles
        operator_mel!(elements, [e, vib], |[e_braket, vib_braket]| coupling(e_braket, vib_braket)).0
    }

    #[test]
    fn test_assemble_matches_operator_mel() {
        let (space, (e, n, vib), old, old_ids) = spaces();
        let basis = space.select_unblocked(|s| odd_projection(s[e].1, s[n].1));
        let old_elements = old.get_filtered_basis(|s| odd_projection(s[old_ids.0].1, s[old_ids.1].1));

        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        assert_eq!(operator.assemble(&basis), old_coupling(&old_elements, old_ids));
    }

    #[test]
    fn test_diag_matches_operator_diag_mel() {
        let (space, (_, n, vib), old, (_, old_n, old_vib)) = spaces();
        let basis = space.select_unblocked(|_| true);

        let operator = factor_diag_mel!([n, vib], |[n, vib]| level(n, vib));
        let reference = operator_diag_mel!(old.get_basis(), [old_n, old_vib], |[n, vib]| level(n, vib)).0;

        assert_eq!(operator.assemble(&basis), reference);
    }

    #[test]
    fn test_assemble_blocks() {
        let (space, (e, n, vib), old, old_ids) = spaces();
        let basis = space.select(|s| odd_projection(s[e].1, s[n].1), |s| s[vib].0);
        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        let blocks = operator.assemble_blocks(&basis);
        assert_eq!(blocks.len(), basis.blocks().len());

        for (matrix, block) in blocks.iter().zip(basis.blocks()) {
            let (old_e, old_n, old_vib) = old_ids;
            let old_elements =
                old.get_filtered_basis(|s| odd_projection(s[old_e].1, s[old_n].1) && s[old_vib].0 == *block.key());

            assert_eq!(*matrix, old_coupling(&old_elements, old_ids), "key = {}", block.key());
        }
    }

    #[test]
    fn test_assemble_between() {
        let (space, (e, n, vib), old, old_ids) = spaces();
        let bra = space.select(|s| odd_projection(s[e].1, s[n].1), |s| s[n].1);
        let ket = space.select_unblocked(|s| s[vib].0 == 1);
        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        let matrix = operator.assemble_between(&bra, &ket);
        let full = old_coupling(&old.get_basis(), old_ids);
        // position of a state in the full enumeration (first factor fastest)
        let position = |indices: &BasisElementIndices| indices[0] + 3 * indices[1] + 6 * indices[2];

        assert_eq!((matrix.nrows(), matrix.ncols()), (bra.len(), ket.len()));
        for (i, bra_state) in bra.elements().enumerate() {
            for (j, ket_state) in ket.elements().enumerate() {
                assert_eq!(
                    matrix[(i, j)],
                    full[(position(bra_state), position(ket_state))],
                    "i = {i}, j = {j}"
                );
            }
        }
    }

    #[test]
    fn test_linear_combination() {
        let (space, (e, n, vib), _, _) = spaces();
        let basis = space.select_unblocked(|_| true);
        let a = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));
        let b = factor_diag_mel!([n, vib], |[n, vib]| level(n, vib));

        let combined = 2.0 * a.clone() + b.clone() * -3.0;
        let expected = 2.0 * a.assemble(&basis) + -3.0 * b.assemble(&basis);

        assert_eq!(combined.assemble(&basis), expected);
        assert_eq!(
            FactorOperator::zero().assemble(&basis),
            Mat::<f64>::zeros(basis.len(), basis.len())
        );
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_operator_of_another_space() {
        let (space, _, _, _) = spaces();
        let (_, (e, _, _), _, _) = spaces();

        factor_diag_mel!([e], |[e]| e.1 as f64).assemble(&space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "bra and ket bases of different factor spaces")]
    fn test_between_different_spaces() {
        let (space, _, _, _) = spaces();
        let (other, (e, _, _), _, _) = spaces();

        let operator = factor_diag_mel!([e], |[e]| e.1 as f64);
        operator.assemble_between(&other.select_unblocked(|_| true), &space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_term_of_two_spaces() {
        let (space, (e, _, _), _, _) = spaces();
        let (_, (_, n, _), _, _) = spaces();

        factor_mel!([e, n], |[e, n]| (e.bra.1 + n.ket.1) as f64).assemble(&space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "operator term acting on a factor twice")]
    fn test_term_acting_twice() {
        let (_, (e, _, _), _, _) = spaces();

        factor_mel!([e, e], |[a, b]| (a.bra.1 + b.ket.1) as f64);
    }
}
