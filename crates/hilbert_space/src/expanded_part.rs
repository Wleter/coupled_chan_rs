//! Parts of operators that act on factors inside a nested factor and on other factors.

use std::collections::{
    BTreeMap,
    HashMap,
};
use std::hash::Hash;
use std::sync::Arc;

use faer::Mat;

use crate::factor_operator::{
    FactorOperator,
    States,
};
use crate::factor_space::{
    Basis,
    Combination,
    FactorSpace,
};
use crate::space::BasisElementIndices;

/// An operator on some factors of a space, at least one of them nested, given as an operator on
/// the factors that the nested ones are made of.
///
/// Its matrix is calculated only between the states in use, because the one on all product states
/// of the factors is usually much larger than the matrix it is needed for.
pub(crate) struct ExpandedPart {
    /// The inner factors of the nested factors with a basis in `bases`, and the other factors.
    space: Arc<FactorSpace>,
    /// Placed in `space`.
    operator: FactorOperator,
    /// For each acting factor, the basis it is made of, or `None` if it is a factor of `space`.
    bases: Vec<Option<Arc<Basis<()>>>>,
}

/// The matrix of an [`ExpandedPart`] between the states in use.
pub(crate) struct ExpandedMatrix {
    matrix: Mat<f64>,
    /// The row of `matrix` of every bra state.
    rows: Vec<usize>,
    /// The column of `matrix` of every ket state.
    cols: Vec<usize>,
}

impl ExpandedMatrix {
    /// Returns the element between the bra state `i` and the ket state `j`.
    pub(crate) fn element(&self, i: usize, j: usize) -> f64 {
        self.matrix[(self.rows[i], self.cols[j])]
    }
}

impl ExpandedPart {
    /// Creates the part of `operator`, which acts on the factors of `outer` at the positions of
    /// `acting` that are paired with `false` and inside those paired with `true`.
    ///
    /// # Panics
    ///
    /// Panics if a factor paired with `true` is not nested, or `operator` acts on other factors.
    pub(crate) fn new(outer: &FactorSpace, acting: &[(usize, bool)], operator: &FactorOperator) -> Self {
        let mut space = FactorSpace::new();
        let mut bases = vec![];
        for &(position, is_inside) in acting {
            if is_inside {
                let basis = outer.nested_basis(position).expect("only nested factors have inner factors");
                space.append(basis.space(), 0..basis.space().keys().len());
                bases.push(Some(Arc::clone(basis)));
            } else {
                space.append(outer, position..position + 1);
                bases.push(None);
            }
        }

        Self {
            operator: operator.placed(&space),
            space: Arc::new(space),
            bases,
        }
    }

    /// Returns the matrix between the states `rows` (bra) and `cols` (ket), given by the indices
    /// of the acting factors.
    pub(crate) fn matrix(
        &self,
        rows: impl Iterator<Item = Vec<usize>>,
        cols: impl Iterator<Item = Vec<usize>>,
    ) -> ExpandedMatrix {
        let (rows, row_states) = numbered(rows);
        let (cols, col_states) = numbered(cols);
        let (bra, ket) = (self.expanded(&row_states), self.expanded(&col_states));
        let matrix = self
            .operator
            .matrix_between(&self.space, States::all(&bra), States::all(&ket));

        ExpandedMatrix { matrix, rows, cols }
    }

    /// Returns the states `states`, given by the indices of the acting factors, as combinations of
    /// the product states of the inner factors.
    fn expanded(&self, states: &[Vec<usize>]) -> Basis<()> {
        let mut terms: Vec<(Vec<usize>, f64)> = vec![];
        let mut lengths = vec![];
        for state in states {
            let mut products = vec![(vec![], 1.0)];
            for (basis, &index) in self.bases.iter().zip(state) {
                products = match basis {
                    None => (products.into_iter())
                        .map(|(indices, coef)| ([indices, vec![index]].concat(), coef))
                        .collect(),
                    Some(basis) => (products.iter())
                        .flat_map(|(indices, coef)| {
                            (basis.terms(index)).map(move |(inner, c)| ([&indices[..], inner.indices()].concat(), coef * c))
                        })
                        .collect(),
                };
            }
            lengths.push(products.len());
            terms.extend(products);
        }

        let (indices, coefs): (Vec<_>, Vec<f64>) = terms.into_iter().unzip();
        let (numbers, elements) = numbered(indices.into_iter());
        let mut terms = numbers.into_iter().zip(coefs);
        let combinations: Vec<Combination> = lengths.into_iter().map(|len| terms.by_ref().take(len).collect()).collect();
        let elements = elements.into_iter().map(BasisElementIndices::new).collect();

        Basis::of_combinations(Arc::clone(&self.space), elements, BTreeMap::from([((), combinations)]))
    }
}

/// Returns the number of every item among the different ones, and the different items in the order
/// of their first appearance.
fn numbered<T: Eq + Hash + Clone>(items: impl Iterator<Item = T>) -> (Vec<usize>, Vec<T>) {
    let mut numbers = HashMap::new();
    let mut different = vec![];
    let items = items
        .map(|item| {
            *numbers.entry(item).or_insert_with_key(|item| {
                different.push(item.clone());
                different.len() - 1
            })
        })
        .collect();

    (items, different)
}
