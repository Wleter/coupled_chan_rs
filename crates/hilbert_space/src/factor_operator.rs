//! Operators on a [`FactorSpace`] given as sums of terms acting on groups of factors.
//!
//! A [`FactorOperator`] is `Σ_t c_t A_t1 ⊗ A_t2 ⊗ ... ⊗ I`: each term is a tensor product of
//! parts acting on disjoint groups of factors, and the identity on all other factors. A part has
//! matrix elements given either by a function of the labels of its factors (symbolic) or by a
//! matrix on the product states of its factors (dense, created by transforms).
//!
//! An operator is independent of any basis; [`FactorOperator::assemble`] and the related methods
//! build its matrix in a [`Basis`] of the space (or between two bases of it). The
//! [`factor_mel!`] and [`factor_diag_mel!`] macros create one-term operators with typed labels,
//! [`FactorOperator::tensor`] combines operators on different factors,
//! [`FactorOperator::transformed`] expresses an operator in the space with one factor transformed
//! by a [`FactorTransform`], and [`FactorOperator::lifted`] turns an operator on an inner space
//! into one on a factor made of a basis of it.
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

use faer::{
    Mat,
    MatRef,
};

use crate::factor_space::{
    AnyFactorId,
    Basis,
    FactorId,
    FactorKey,
    FactorSpace,
    InnerState,
    check_factor,
};
use crate::factor_transform::{
    FactorTransform,
    TransformMatrix,
};
use crate::operator::Braket;
use crate::product_transform::{
    TransformedBasis,
    TransformedState,
};
use crate::space::{
    BasisElementIndices,
    SubspaceBasis,
    SubspaceElement,
};

type LabelMel = dyn Fn(&[Braket<&SubspaceElement>]) -> f64 + Send + Sync;

#[derive(Clone)]
enum PartMel {
    /// Function of the bra and ket labels of the acting factors, in the order of `acting`.
    Symbolic(Arc<LabelMel>),
    /// Matrix on the product states of the acting factors; state `Σ_k i_k strides[k]` has state
    /// `i_k` of factor `acting[k]` (first acting factor fastest).
    Dense { matrix: Arc<Mat<f64>>, strides: Vec<usize> },
}

#[derive(Clone)]
struct Part {
    /// Factor indices the part acts on.
    acting: Vec<usize>,
    /// Keys of the acting factors, checked against the space at assembly.
    keys: Vec<FactorKey>,
    /// Whether the part is diagonal on the acting factors too, so that only identical states are
    /// coupled and its elements are never evaluated off the diagonal.
    diagonal: bool,
    mel: PartMel,
}

#[derive(Clone)]
struct Term {
    coef: f64,
    /// Parts on disjoint groups of factors, multiplied together.
    parts: Vec<Part>,
}

/// An operator on a [`FactorSpace`]: a sum of terms, each a tensor product of parts acting on
/// groups of factors, and the identity on the others.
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
            let parts: Vec<String> = (term.parts.iter())
                .map(|part| {
                    let kind = match (&part.mel, part.diagonal) {
                        (PartMel::Dense { .. }, _) => "dense",
                        (PartMel::Symbolic(_), true) => "diag",
                        (PartMel::Symbolic(_), false) => "",
                    };

                    format!("{kind}{:?}", part.acting)
                })
                .collect();

            list.entry(&format_args!("{} * {}", term.coef, parts.join(" ⊗ ")));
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
                coef: 1.0,
                parts: vec![Part {
                    acting,
                    keys,
                    diagonal,
                    mel: PartMel::Symbolic(Arc::new(mel)),
                }],
            }],
        }
    }

    /// Returns the tensor product `self ⊗ other` of operators acting on different factors: the
    /// sum of the products of every term of `self` with every term of `other`.
    ///
    /// # Panics
    ///
    /// Panics if a term of `self` and a term of `other` act on a common factor position.
    pub fn tensor(&self, other: &Self) -> Self {
        let mut terms = Vec::with_capacity(self.terms.len() * other.terms.len());
        for a in &self.terms {
            for b in &other.terms {
                assert!(
                    (a.parts.iter().flat_map(|p| &p.acting)).all(|f| b.parts.iter().all(|p| !p.acting.contains(f))),
                    "tensor product of operators acting on a common factor"
                );

                terms.push(Term {
                    coef: a.coef * b.coef,
                    parts: a.parts.iter().chain(&b.parts).cloned().collect(),
                });
            }
        }

        Self { terms }
    }

    /// Returns the operator on the factor `factor` of `space`, made of the states of a basis
    /// ([`FactorSpace::push_basis`]), given the operator on the inner space of that basis.
    ///
    /// The result is one dense part on `factor`, the matrix of the operator in the inner basis.
    /// Operators coupling several such factors are tensor products of lifted operators
    /// ([`FactorOperator::tensor`]).
    ///
    /// # Panics
    ///
    /// Panics if `factor` is not a factor of `space`, or the operator acts on a factor that is not
    /// in the inner space.
    pub fn lifted(&self, space: &FactorSpace, factor: FactorId<InnerState>) -> Self {
        let key = factor.erase().key();
        check_factor(space.keys(), factor.index(), key);

        let states: Vec<&InnerState> = (space.factors()[factor.index()].elements().iter())
            .map(|label| factor.cast_ref(label))
            .collect();
        let elements: Vec<&BasisElementIndices> = states.iter().map(|state| state.indices()).collect();

        // all states come from one basis, and factors are never empty
        let mut matrix = Mat::zeros(elements.len(), elements.len());
        self.add_elements(states[0].space(), &elements, &elements, &mut matrix);

        Self {
            terms: vec![Term {
                coef: 1.0,
                parts: vec![Part {
                    acting: vec![factor.index()],
                    keys: vec![key],
                    diagonal: false,
                    mel: PartMel::Dense {
                        matrix: Arc::new(matrix),
                        strides: vec![1],
                    },
                }],
            }],
        }
    }

    /// Returns the operator in the space with the factor of `transform` replaced by its new states
    /// ([`FactorSpace::transformed`]), given the operator in `space`, the space before the
    /// transform.
    ///
    /// Every part acting on the transformed factor `f` becomes the dense matrix
    /// `Tᵀ A T`, where `A` is the matrix of the part on the product states of its factors and
    /// `T = U ⊗ I` applies the transform matrix `U` to factor `f` only. With a truncating
    /// transform this is the projection of the part onto the kept states. Other parts are
    /// unchanged, which relies on orthonormal columns of `U` (`UᵀU = I`, so that the identity on
    /// `f` stays the identity).
    ///
    /// # Panics
    ///
    /// Panics if the transformed factor or a factor the operator acts on is not a factor of
    /// `space`, or a part acting on the transformed factor and other factors would exceed the
    /// dense limit of the transform ([`FactorTransform::with_dense_limit`]).
    pub fn transformed<L>(&self, space: &FactorSpace, transform: &FactorTransform<L>) -> Self {
        let factor = transform.factor();
        check_factor(space.keys(), factor.index(), factor.key());

        let terms = (self.terms.iter())
            .map(|term| {
                let parts = (term.parts.iter())
                    .map(|part| {
                        part.check(space);

                        match part.acting.iter().position(|&f| f == factor.index()) {
                            Some(position) => part.transformed(space.factors(), position, transform),
                            None => part.clone(),
                        }
                    })
                    .collect();

                Term { coef: term.coef, parts }
            })
            .collect();

        Self { terms }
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

    /// Returns the matrix of the operator in the transformed basis `basis`, `Uᵀ O U` with `O` in
    /// the underlying states, including elements between different blocks.
    ///
    /// # Panics
    ///
    /// Panics if a term acts on a factor that is not in the basis's space.
    pub fn assemble_transformed<K, L>(&self, basis: &TransformedBasis<K, L>) -> Mat<f64> {
        let states: Vec<&TransformedState<L>> = basis.states().collect();

        self.combined_elements(basis.space(), (basis.elements(), &states), (basis.elements(), &states))
    }

    /// Returns the matrix of the operator with rows in the transformed basis `bra` and columns in
    /// the transformed basis `ket`, `Uᵀ O V`, two bases of the same factor space.
    ///
    /// # Panics
    ///
    /// Panics if the bases belong to spaces with different factors, or a term acts on a factor
    /// that is not in their space.
    pub fn assemble_transformed_between<K, L, K2, L2>(
        &self,
        bra: &TransformedBasis<K, L>,
        ket: &TransformedBasis<K2, L2>,
    ) -> Mat<f64> {
        assert!(
            bra.space().keys() == ket.space().keys(),
            "bra and ket bases of different factor spaces"
        );
        let rows: Vec<&TransformedState<L>> = bra.states().collect();
        let cols: Vec<&TransformedState<L2>> = ket.states().collect();

        self.combined_elements(bra.space(), (bra.elements(), &rows), (ket.elements(), &cols))
    }

    /// Returns the diagonal blocks of the matrix of the operator in the transformed basis
    /// `basis`, one per block in the same order.
    ///
    /// Only the underlying states of one block at a time are assembled, and elements between
    /// different blocks are not computed; use it for operators that conserve the block key.
    ///
    /// # Panics
    ///
    /// Panics if a term acts on a factor that is not in the basis's space.
    pub fn assemble_transformed_blocks<K, L>(&self, basis: &TransformedBasis<K, L>) -> Vec<Mat<f64>> {
        basis
            .blocks()
            .iter()
            .map(|block| {
                let states: Vec<&TransformedState<L>> = block.states().iter().collect();

                self.combined_elements(basis.space(), (basis.elements(), &states), (basis.elements(), &states))
            })
            .collect()
    }

    /// Returns `Uᵀ O V` between the new states `rows` and `cols` of `space`, each given with the
    /// underlying states its terms index: `O` is assembled between the underlying states the rows
    /// and the columns refer to, then transformed in two steps (`O V`, then `Uᵀ (O V)`), linear in
    /// the number of terms.
    fn combined_elements<L, L2>(
        &self,
        space: &FactorSpace,
        (row_underlying, rows): (&[BasisElementIndices], &[&TransformedState<L>]),
        (col_underlying, cols): (&[BasisElementIndices], &[&TransformedState<L2>]),
    ) -> Mat<f64> {
        let UsedElements {
            elements: row_elements,
            terms: row_terms,
        } = used_elements(row_underlying, rows);
        let UsedElements {
            elements: col_elements,
            terms: col_terms,
        } = used_elements(col_underlying, cols);

        let mut matrix = Mat::zeros(row_elements.len(), col_elements.len());
        self.add_elements(space, &row_elements, &col_elements, &mut matrix);

        let half: Mat<f64> = Mat::from_fn(row_elements.len(), cols.len(), |a, j| {
            col_terms[j].iter().map(|&(b, c)| c * matrix[(a, b)]).sum()
        });

        Mat::from_fn(rows.len(), cols.len(), |i, j| {
            row_terms[i].iter().map(|&(a, c)| c * half[(a, j)]).sum()
        })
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
            (self.terms.iter().flat_map(|t| &t.parts)).all(|p| p.acting == [factor.index()]),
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
    /// Per term, the column states are grouped by their key on the factors outside its
    /// non-diagonal parts, and each row is evaluated only against the columns of its group: other
    /// pairs differ on a factor where the term is the identity or diagonal.
    fn add_elements(
        &self,
        space: &FactorSpace,
        rows: &[&BasisElementIndices],
        cols: &[&BasisElementIndices],
        matrix: &mut Mat<f64>,
    ) {
        let factors = space.factors();

        for term in &self.terms {
            term.parts.iter().for_each(|part| part.check(space));

            let free: Vec<usize> = (term.parts.iter())
                .filter(|part| !part.diagonal)
                .flat_map(|part| part.acting.iter().copied())
                .collect();
            let row_keys = spectator_keys(factors, rows.iter().copied(), &free);
            let col_keys = spectator_keys(factors, cols.iter().copied(), &free);

            let mut col_groups: HashMap<usize, Vec<usize>> = HashMap::new();
            for (j, key) in col_keys.into_iter().enumerate() {
                col_groups.entry(key).or_default().push(j);
            }

            let mut brakets = Vec::new();
            for (i, key) in row_keys.iter().enumerate() {
                let Some(group) = col_groups.get(key) else {
                    continue;
                };

                for &j in group {
                    let mut value = term.coef;
                    for part in &term.parts {
                        value *= part.element(factors, rows[i], cols[j], &mut brakets);
                        if value == 0.0 {
                            break;
                        }
                    }

                    matrix[(i, j)] += value;
                }
            }
        }
    }
}

impl Part {
    /// Panics unless every acting factor of the part is a factor of `space`, and a dense matrix
    /// has the size of the product of the acting factors.
    fn check(&self, space: &FactorSpace) {
        for (&factor, &key) in self.acting.iter().zip(&self.keys) {
            check_factor(space.keys(), factor, key);
        }

        if let PartMel::Dense { matrix, .. } = &self.mel {
            let size: usize = self.acting.iter().map(|&f| space.factors()[f].size()).product();
            assert_eq!(matrix.nrows(), size, "dense part of another size than its factors");
        }
    }

    /// Returns the element of the part between the states `bra` and `ket`; `brakets` is a buffer
    /// for the labels passed to a symbolic element function.
    fn element<'a>(
        &self,
        factors: &'a [SubspaceBasis],
        bra: &BasisElementIndices,
        ket: &BasisElementIndices,
        brakets: &mut Vec<Braket<&'a SubspaceElement>>,
    ) -> f64 {
        match &self.mel {
            PartMel::Symbolic(mel) => {
                let label = |indices: &BasisElementIndices, f: usize| &factors[f].elements()[indices[f]];

                brakets.clear();
                brakets.extend((self.acting.iter()).map(|&f| Braket::new(label(bra, f), label(ket, f))));

                mel(brakets)
            }
            PartMel::Dense { matrix, strides } => {
                let index = |indices: &BasisElementIndices| -> usize {
                    self.acting.iter().zip(strides).map(|(&f, stride)| indices[f] * stride).sum()
                };

                matrix[(index(bra), index(ket))]
            }
        }
    }

    /// Returns the matrix of the part on the product states of its acting factors (see
    /// [`PartMel::Dense`]).
    fn dense_matrix(&self, factors: &[SubspaceBasis]) -> Mat<f64> {
        match &self.mel {
            PartMel::Dense { matrix, .. } => matrix.as_ref().clone(),
            PartMel::Symbolic(mel) => {
                let sizes: Vec<usize> = self.acting.iter().map(|&f| factors[f].size()).collect();
                let size = sizes.iter().product();

                // labels of the acting factors in every product state
                let states: Vec<Vec<&SubspaceElement>> = (0..size)
                    .map(|mut state| {
                        (self.acting.iter().zip(&sizes))
                            .map(|(&f, &factor_size)| {
                                let label = &factors[f].elements()[state % factor_size];
                                state /= factor_size;

                                label
                            })
                            .collect()
                    })
                    .collect();

                let mut brakets = Vec::with_capacity(self.acting.len());
                let mut element = |a: usize, b: usize| {
                    brakets.clear();
                    brakets.extend(states[a].iter().zip(&states[b]).map(|(&bra, &ket)| Braket::new(bra, ket)));

                    mel(&brakets)
                };

                if self.diagonal {
                    Mat::from_fn(size, size, |a, b| if a == b { element(a, b) } else { 0.0 })
                } else {
                    Mat::from_fn(size, size, element)
                }
            }
        }
    }

    /// Returns the part with its factor at `position` in `acting` transformed by `transform`.
    fn transformed<L>(&self, factors: &[SubspaceBasis], position: usize, transform: &FactorTransform<L>) -> Self {
        let u = transform.matrix();
        let mut sizes: Vec<usize> = self.acting.iter().map(|&f| factors[f].size()).collect();
        let old_size: usize = sizes.iter().product();
        let new_size = old_size / u.nrows() * u.ncols();

        if let Some(limit) = transform.dense_limit()
            && self.acting.len() > 1
        {
            let size = old_size.max(new_size);
            assert!(size <= limit, "dense part of {size} states exceeds the limit of {limit}");
        }

        let stride = sizes[..position].iter().product();
        let half = transform_rows(self.dense_matrix(factors).as_ref(), stride, u);
        let matrix = transform_rows(half.transpose(), stride, u).transpose().to_owned();

        sizes[position] = u.ncols();
        let strides = (sizes.iter())
            .scan(1, |stride, &size| {
                let current = *stride;
                *stride *= size;

                Some(current)
            })
            .collect();

        let mut keys = self.keys.clone();
        keys[position] = transform.new_key();

        Self {
            acting: self.acting.clone(),
            keys,
            diagonal: false,
            mel: PartMel::Dense {
                matrix: Arc::new(matrix),
                strides,
            },
        }
    }
}

/// Returns `(I ⊗ Uᵀ ⊗ I) m` for the rows of `m` numbered as product states in which the factor
/// transformed by `u` has stride `stride`: the rows of the result are the product states with
/// that factor replaced by the columns of `u`, in the same numbering. A sparse `u` costs time
/// proportional to its number of terms per element of the result.
fn transform_rows(m: MatRef<f64>, stride: usize, u: &TransformMatrix) -> Mat<f64> {
    let (old, new) = (u.nrows(), u.ncols());
    let outer = m.nrows() / (stride * old);

    Mat::from_fn(stride * new * outer, m.ncols(), |row, col| {
        let (inner, rest) = (row % stride, row / stride);
        let (k, high) = (rest % new, rest / new);

        u.dot_column(k, |i| m[(inner + stride * (i + old * high), col)])
    })
}

/// Returns, for each product state in `elements`, the mixed-radix index of its states in the
/// subspaces not listed in `action_indices`.
///
/// An operator acting only on `action_indices` couples two product states only if their keys are
/// equal. The key is bounded by the product of the subspace sizes, so it fits in `usize`.
fn spectator_keys<'e>(
    subspaces: &[SubspaceBasis],
    elements: impl IntoIterator<Item = &'e BasisElementIndices>,
    action_indices: &[usize],
) -> Vec<usize> {
    let spectators: Vec<(usize, usize)> = (subspaces.iter().enumerate())
        .filter(|(index, _)| !action_indices.contains(index))
        .map(|(index, subspace)| (index, subspace.size()))
        .collect();

    elements
        .into_iter()
        .map(|indices| spectators.iter().fold(0, |key, &(index, size)| key * size + indices[index]))
        .collect()
}

/// Underlying states used by a list of transformed states, see [`used_elements`].
struct UsedElements<'u> {
    /// The used underlying states, in index order.
    elements: Vec<&'u BasisElementIndices>,
    /// The terms of every transformed state, with indices into `elements`.
    terms: Vec<Vec<(usize, f64)>>,
}

/// Returns the states of `underlying` that the terms of `states` refer to, and the terms
/// reindexed into them.
fn used_elements<'u, L>(underlying: &'u [BasisElementIndices], states: &[&TransformedState<L>]) -> UsedElements<'u> {
    let mut used: Vec<usize> = states.iter().flat_map(|s| s.terms.iter().map(|&(i, _)| i)).collect();
    used.sort_unstable();
    used.dedup();

    let position: HashMap<usize, usize> = used.iter().enumerate().map(|(p, &i)| (i, p)).collect();
    let terms: Vec<Vec<(usize, f64)>> = (states.iter())
        .map(|s| s.terms.iter().map(|&(i, c)| (position[&i], c)).collect())
        .collect();
    let elements: Vec<&BasisElementIndices> = used.iter().map(|&i| &underlying[i]).collect();

    UsedElements { elements, terms }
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

    /// A space with the factors electron spin, nuclear spin and vibration, in this order.
    fn spaces() -> (Arc<FactorSpace>, Ids) {
        let mut space = FactorSpace::new();
        let ids = (
            space.push_factor(ELECTRON.to_vec()),
            space.push_factor(NUCLEAR.to_vec()),
            space.push_factor(VIBRATIONAL.to_vec()),
        );

        (Arc::new(space), ids)
    }

    /// The labels of the product state with the factor indices `indices`, read from the constants
    /// directly (independent of `FactorSpace`).
    fn labels(indices: &BasisElementIndices) -> (ElectronSpin, NuclearSpin, Vibrational) {
        (ELECTRON[indices[0]], NUCLEAR[indices[1]], VIBRATIONAL[indices[2]])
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

    /// The matrix of `coupling` (acting on the electron and vibrational factors) between the
    /// product states `bras` and `kets`, with the Kronecker delta on the nuclear spin written out.
    fn coupling_reference<'a>(
        bras: impl IntoIterator<Item = &'a BasisElementIndices>,
        kets: impl IntoIterator<Item = &'a BasisElementIndices>,
    ) -> Mat<f64> {
        let bras: Vec<_> = bras.into_iter().map(labels).collect();
        let kets: Vec<_> = kets.into_iter().map(labels).collect();

        Mat::from_fn(bras.len(), kets.len(), |i, j| {
            let ((e_bra, n_bra, vib_bra), (e_ket, n_ket, vib_ket)) = (bras[i], kets[j]);

            if n_bra == n_ket {
                coupling(Braket::new(e_bra, e_ket), Braket::new(vib_bra, vib_ket))
            } else {
                0.0
            }
        })
    }

    #[test]
    fn test_assemble() {
        let (space, (e, n, vib)) = spaces();
        let basis = space.select_unblocked(|s| odd_projection(s[e].1, s[n].1));

        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        assert_eq!(
            operator.assemble(&basis),
            coupling_reference(basis.elements(), basis.elements())
        );
    }

    #[test]
    fn test_assemble_diag() {
        let (space, (_, n, vib)) = spaces();
        let basis = space.select_unblocked(|_| true);

        let operator = factor_diag_mel!([n, vib], |[n, vib]| level(n, vib));
        let reference = Mat::from_fn(basis.len(), basis.len(), |i, j| {
            let (_, n, vib) = labels(basis.element(i));

            if i == j { level(n, vib) } else { 0.0 }
        });

        assert_eq!(operator.assemble(&basis), reference);
    }

    #[test]
    fn test_assemble_blocks() {
        let (space, (e, n, vib)) = spaces();
        let basis = space.select(|s| odd_projection(s[e].1, s[n].1), |s| s[vib].0);
        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        let blocks = operator.assemble_blocks(&basis);
        assert_eq!(blocks.len(), basis.blocks().len());

        for (matrix, block) in blocks.iter().zip(basis.blocks()) {
            assert_eq!(
                *matrix,
                coupling_reference(block.elements(), block.elements()),
                "key = {}",
                block.key()
            );
        }
    }

    #[test]
    fn test_assemble_between() {
        let (space, (e, n, vib)) = spaces();
        let bra = space.select(|s| odd_projection(s[e].1, s[n].1), |s| s[n].1);
        let ket = space.select_unblocked(|s| s[vib].0 == 1);
        let operator = factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        let matrix = operator.assemble_between(&bra, &ket);

        assert_eq!(matrix, coupling_reference(bra.elements(), ket.elements()));
    }

    #[test]
    fn test_linear_combination() {
        let (space, (e, n, vib)) = spaces();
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
    fn test_tensor() {
        let (space, (e, n, vib)) = spaces();
        let basis = space.select(|s| odd_projection(s[e].1, s[n].1), |s| s[n].1);
        let flip = |e: Braket<ElectronSpin>| (3 * e.bra.1 - e.ket.1) as f64;
        let excite = |vib: Braket<Vibrational>| (vib.bra.0 - 2 * vib.ket.0 + 1) as f64;
        let shift = |n: NuclearSpin| (n.1 + 3) as f64;

        let a = 2.0 * factor_mel!([e], |[e]| flip(e));
        let b = factor_mel!([vib], |[vib]| excite(vib)) + factor_diag_mel!([n], |[n]| shift(n));

        // a ⊗ (b_1 + b_2) as one symbolic term per product
        let expected = 2.0 * factor_mel!([e, vib], |[e, vib]| flip(e) * excite(vib))
            + 2.0 * factor_mel!([e, n], |[e, n]| if n.bra == n.ket { flip(e) * shift(n.bra) } else { 0.0 });

        let product = a.tensor(&b);
        assert_eq!(product.assemble(&basis), expected.assemble(&basis));
        assert_eq!(b.tensor(&a).assemble(&basis), expected.assemble(&basis));
        assert_eq!(format!("{product:?}"), "[2 * [0] ⊗ [2], 2 * [0] ⊗ diag[1]]");
    }

    #[test]
    #[should_panic(expected = "tensor product of operators acting on a common factor")]
    fn test_tensor_common_factor() {
        let (_, (e, n, vib)) = spaces();

        factor_mel!([e, vib], |[e, vib]| coupling(e, vib)).tensor(&factor_diag_mel!([n, vib], |[n, vib]| level(n, vib)));
    }

    fn spin_spin(e: Braket<ElectronSpin>, n: Braket<NuclearSpin>) -> f64 {
        (5 * e.bra.1 + 3 * e.ket.1 + 2 * n.bra.1 - n.ket.1) as f64
    }

    fn electron_op(e: FactorId<ElectronSpin>) -> FactorOperator {
        factor_mel!([e], |[e]| (e.bra.1 - 2 * e.ket.1 + 1) as f64)
    }

    /// Space of the electron and nuclear spins, and its basis of odd total projection.
    fn spin_basis() -> (Basis<()>, FactorId<ElectronSpin>, FactorId<NuclearSpin>) {
        let mut inner = FactorSpace::new();
        let e = inner.push_factor(ELECTRON.to_vec());
        let n = inner.push_factor(NUCLEAR.to_vec());
        let basis = Arc::new(inner).select_unblocked(|s| odd_projection(s[e].1, s[n].1));

        (basis, e, n)
    }

    #[test]
    fn test_lifted_matches_flat() {
        let (flat, (e, n, vib)) = spaces();
        let flat_basis = flat.select_unblocked(|s| odd_projection(s[e].1, s[n].1) && s[vib].0 > 0);
        let vib_op = |vib: FactorId<Vibrational>| factor_mel!([vib], |[v]| (v.bra.0 + 3 * v.ket.0) as f64);

        let flat_op = factor_mel!([e, n], |[e, n]| spin_spin(e, n))
            + electron_op(e).tensor(&vib_op(vib))
            + factor_mel!([e, vib], |[e, vib]| coupling(e, vib));

        // the spin states as one factor; with an unblocked inner basis the nested states have the
        // flat order
        let (spins, inner_e, inner_n) = spin_basis();
        let mut outer = FactorSpace::new();
        let pair = outer.push_basis(&spins);
        let outer_vib = outer.push_factor(VIBRATIONAL.to_vec());
        let outer = Arc::new(outer);
        let nested_basis = outer.select_unblocked(|s| s[outer_vib].0 > 0);

        let nested_op = factor_mel!([inner_e, inner_n], |[e, n]| spin_spin(e, n)).lifted(&outer, pair)
            + electron_op(inner_e).lifted(&outer, pair).tensor(&vib_op(outer_vib))
            + factor_mel!([pair, outer_vib], |[p, vib]| {
                if p.bra[inner_n] == p.ket[inner_n] {
                    coupling(Braket::new(p.bra[inner_e], p.ket[inner_e]), vib)
                } else {
                    0.0
                }
            });

        assert_eq!(nested_op.assemble(&nested_basis), flat_op.assemble(&flat_basis));
    }

    #[test]
    fn test_lifted_on_two_factors() {
        // two copies of the spins, as four flat factors and as two factors of one inner basis
        let mut flat = FactorSpace::new();
        let (e_a, n_a) = (flat.push_factor(ELECTRON.to_vec()), flat.push_factor(NUCLEAR.to_vec()));
        let (e_b, n_b) = (flat.push_factor(ELECTRON.to_vec()), flat.push_factor(NUCLEAR.to_vec()));
        let flat_basis =
            Arc::new(flat).select_unblocked(|s| odd_projection(s[e_a].1, s[n_a].1) && odd_projection(s[e_b].1, s[n_b].1));
        let flat_op = factor_mel!([e_a, n_a], |[e, n]| spin_spin(e, n)).tensor(&electron_op(e_b));

        let (spins, e, n) = spin_basis();
        let mut outer = FactorSpace::new();
        let (a, b) = (outer.push_basis(&spins), outer.push_basis(&spins));
        let outer = Arc::new(outer);
        let nested_op = factor_mel!([e, n], |[e, n]| spin_spin(e, n))
            .lifted(&outer, a)
            .tensor(&electron_op(e).lifted(&outer, b));

        assert_eq!(
            nested_op.assemble(&outer.select_unblocked(|_| true)),
            flat_op.assemble(&flat_basis)
        );
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_lifted_operator_of_another_inner_space() {
        let (spins, _, _) = spin_basis();
        let (_, other_e, _) = spin_basis();
        let mut outer = FactorSpace::new();
        let pair = outer.push_basis(&spins);

        electron_op(other_e).lifted(&outer, pair);
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_operator_of_another_space() {
        let (space, _) = spaces();
        let (_, (e, _, _)) = spaces();

        factor_diag_mel!([e], |[e]| e.1 as f64).assemble(&space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "bra and ket bases of different factor spaces")]
    fn test_between_different_spaces() {
        let (space, _) = spaces();
        let (other, (e, _, _)) = spaces();

        let operator = factor_diag_mel!([e], |[e]| e.1 as f64);
        operator.assemble_between(&other.select_unblocked(|_| true), &space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_term_of_two_spaces() {
        let (space, (e, _, _)) = spaces();
        let (_, (_, n, _)) = spaces();

        factor_mel!([e, n], |[e, n]| (e.bra.1 + n.ket.1) as f64).assemble(&space.select_unblocked(|_| true));
    }

    #[test]
    #[should_panic(expected = "operator term acting on a factor twice")]
    fn test_term_acting_twice() {
        let (_, (e, _, _)) = spaces();

        factor_mel!([e, e], |[a, b]| (a.bra.1 + b.ket.1) as f64);
    }
}
