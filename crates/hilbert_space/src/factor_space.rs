//! Factor spaces and the blocked bases selected from them.
//!
//! A [`FactorSpace`] is an ordered list of factors, each a list of labelled states of an arbitrary
//! type; [`FactorSpace::push_factor`] returns a typed [`FactorId`] for reading the labels. A
//! [`Basis`] is a selection of product states of a factor space, partitioned into [`Block`]s by a
//! key (e.g. conserved quantum numbers). Its states are ordered by block key and, within a
//! block, in enumeration order of the product space, with the first factor varying fastest.
//!
//! Labels are read in one way everywhere: a [`ProductState`] `x`, given to the closures of
//! [`FactorSpace::select`] and by [`Basis::element`] or [`Basis::terms`], has the label `x[id]` of
//! the factor `id`.
//!
//! A basis can also consist of combinations of product states ([`Basis::combined`],
//! [`Basis::eigenstates`], [`Basis::symmetrised`]). A basis of product states can itself be a
//! factor of another space ([`FactorSpace::push_basis`]), with [`InnerState`] labels that give the
//! labels of the inner factors.

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{
    Index,
    Range,
};
use std::sync::Arc;
use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

use crate::cast_variant;
use crate::space::{
    BasisElementIndices,
    BasisElementIter,
    DynSubspaceElement,
    SubspaceBasis,
    SubspaceElement,
};

/// Identifies one factor (its labels) across the spaces that contain it: a factor keeps its key
/// in a space derived by transforming another factor, and a replaced factor gets a new key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FactorKey(u64);

impl FactorKey {
    pub(crate) fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);

        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Message of the panics for a handle that a space does not have.
pub(crate) const UNKNOWN_FACTOR: &str = "factor id of another factor space or of a replaced factor";

/// A typed handle to a factor of a [`FactorSpace`] whose labels have type `T`.
///
/// A handle is valid for the space that created it and for spaces derived from it that contain the
/// factor: those with *other* factors transformed or replaced, and subspaces with the factor. Using
/// it with any other space panics.
pub struct FactorId<T> {
    index: usize,
    key: FactorKey,
    phantom: PhantomData<fn() -> T>,
}

impl<T> FactorId<T> {
    /// Returns the position of the factor in the space that created the handle.
    ///
    /// The position can be another one in a space derived by [`FactorSpace::subspace`] or
    /// [`FactorSpace::replaced`]; [`FactorSpace::position`] gives the one in a given space.
    pub(crate) fn index(self) -> usize {
        self.index
    }

    pub(crate) fn new(index: usize, key: FactorKey) -> Self {
        Self {
            index,
            key,
            phantom: PhantomData,
        }
    }

    /// Returns the handle without the label type, for lists of factors of different types.
    pub fn erase(self) -> AnyFactorId {
        AnyFactorId {
            index: self.index,
            key: self.key,
        }
    }
}

impl<T: DynSubspaceElement + Clone> FactorId<T> {
    /// Returns a copy of `label`, a label of this factor.
    ///
    /// # Panics
    ///
    /// Panics if `label` is not of type `T`.
    pub fn cast(self, label: &SubspaceElement) -> T {
        self.cast_ref(label).clone()
    }
}

impl<T: DynSubspaceElement> FactorId<T> {
    /// Returns `label`, a label of this factor, as its type `T`.
    ///
    /// # Panics
    ///
    /// Panics if `label` is not of type `T`.
    pub fn cast_ref(self, label: &SubspaceElement) -> &T {
        cast_variant!(label, T)
    }
}

/// A handle to a factor of a [`FactorSpace`] without the label type; see [`FactorId::erase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnyFactorId {
    index: usize,
    key: FactorKey,
}

impl AnyFactorId {
    /// Returns the position of the factor in the space that created the handle, see
    /// [`FactorId::index`].
    pub(crate) fn index(self) -> usize {
        self.index
    }

    pub(crate) fn key(self) -> FactorKey {
        self.key
    }
}

impl<T> Clone for FactorId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for FactorId<T> {}

impl<T> PartialEq for FactorId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.key == other.key
    }
}

impl<T> Eq for FactorId<T> {}

impl<T> fmt::Debug for FactorId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("FactorId").field(&self.index).finish()
    }
}

/// One product state of a [`FactorSpace`]; `x[id]` is the label of the factor `id` in the state
/// `x`.
///
/// # Panics
///
/// Reading a label panics if `id` is not a factor of the space of the state.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use hilbert_space::factor_space::FactorSpace;
///
/// let mut space = FactorSpace::new();
/// let level = space.push_factor(vec!["ground", "excited"]);
/// let spin = space.push_factor(vec![-1, 1]);
/// let basis = Arc::new(space).select_unblocked(|x| x[spin] == 1);
///
/// let state = basis.element(1);
/// assert_eq!((state[level], state[spin]), ("excited", 1));
/// assert_eq!(state.index_of(level), 1);
/// ```
#[derive(Clone, Copy)]
pub struct ProductState<'a> {
    space: &'a FactorSpace,
    indices: &'a BasisElementIndices,
}

impl<'a> ProductState<'a> {
    /// Returns the space of the state.
    pub fn space(self) -> &'a FactorSpace {
        self.space
    }

    fn label<T: DynSubspaceElement>(self, id: FactorId<T>) -> &'a T {
        let position = self.space.position(id);

        id.cast_ref(&self.space.factors[position].elements()[self.indices[position]])
    }

    /// Returns the index of the state of factor `id` among the states of this factor, i.e. of its
    /// label in [`FactorSpace::factor_labels`].
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a factor of the space of the state.
    pub fn index_of<T>(self, id: FactorId<T>) -> usize {
        self.indices[self.space.position(id)]
    }

    /// Returns the indices of the states of all factors, in the order of the factors in the space
    /// ([`FactorSpace::position`]).
    pub fn indices(self) -> &'a [usize] {
        self.indices
    }

    /// Returns the indices ([`Self::indices`]) of the state with the states of the factors of every
    /// pair exchanged, e.g. for [`Basis::symmetrised`].
    ///
    /// The factors of a pair should have the same labels in the same order.
    ///
    /// # Panics
    ///
    /// Panics if a factor is not in the space of the state.
    pub fn swapped(self, pairs: impl IntoIterator<Item = (AnyFactorId, AnyFactorId)>) -> Vec<usize> {
        let mut indices = self.indices.to_vec();
        for (a, b) in pairs {
            indices.swap(self.space.position_of(a), self.space.position_of(b));
        }

        indices
    }
}

impl<T: DynSubspaceElement> Index<FactorId<T>> for ProductState<'_> {
    type Output = T;

    fn index(&self, id: FactorId<T>) -> &Self::Output {
        self.label(id)
    }
}

impl fmt::Debug for ProductState<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let labels = (self.space.factors.iter())
            .zip(self.indices.iter())
            .map(|(factor, &index)| &factor.elements()[index]);

        f.debug_list().entries(labels).finish()
    }
}

/// An ordered list of factors, the product of which is the space bases are selected from.
///
/// Every factor has a unique key, which its [`FactorId`] and the operators acting on it check. A
/// space is built once and then shared (e.g. behind an [`Arc`]); it is not [`Clone`], so a
/// modified copy can never share keys with it, except through
/// [`FactorSpace::transformed`](crate::factor_transform), [`FactorSpace::subspace`] and
/// [`FactorSpace::replaced`], which keep the keys of the untouched factors on purpose.
#[derive(Debug, Default)]
pub struct FactorSpace {
    pub(crate) keys: Vec<FactorKey>,
    pub(crate) factors: Vec<SubspaceBasis>,
    /// The bases that nested factors are made of, by the key of the factor.
    pub(crate) nested: Vec<(FactorKey, Arc<Basis<()>>)>,
}

/// Where a space has a factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FactorPlace {
    /// It is the factor at this position.
    At(usize),
    /// It is inside the nested factor at this position, at any depth.
    Inside(usize),
}

impl FactorSpace {
    /// Creates a space without factors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a factor with the states `labels` and returns its handle.
    ///
    /// # Panics
    ///
    /// Panics if `labels` is empty.
    pub fn push_factor<T: DynSubspaceElement>(&mut self, labels: Vec<T>) -> FactorId<T> {
        let key = FactorKey::next();
        self.factors.push(SubspaceBasis::new(labels));
        self.keys.push(key);

        FactorId::new(self.factors.len() - 1, key)
    }

    /// Appends a factor whose states are the states of `basis`, a basis of another space, in
    /// basis order, and returns its handle.
    ///
    /// The labels are [`InnerState`]s, which give the labels of the inner factors; operators on
    /// the inner space act on the factor through
    /// [`FactorOperator::lifted`](crate::factor_operator::FactorOperator::lifted).
    ///
    /// # Panics
    ///
    /// Panics if `basis` is empty or its states are combinations of product states.
    pub fn push_basis<K>(&mut self, basis: &Basis<K>) -> FactorId<InnerState> {
        let labels = basis
            .elements()
            .map(|state| InnerState {
                space: Arc::clone(basis.space()),
                indices: Arc::new(state.indices.clone()),
            })
            .collect();

        self.push_factor(labels)
    }

    /// Returns the factors in order.
    pub fn factors(&self) -> &[SubspaceBasis] {
        &self.factors
    }

    pub(crate) fn keys(&self) -> &[FactorKey] {
        &self.keys
    }

    /// Returns the position of the factor `id` in this space, i.e. of its state in
    /// [`ProductState::indices`].
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a factor of this space.
    pub fn position<T>(&self, id: FactorId<T>) -> usize {
        self.position_of(id.erase())
    }

    pub(crate) fn position_of(&self, id: AnyFactorId) -> usize {
        match self.place(id.index, id.key) {
            Some(FactorPlace::At(position)) => position,
            Some(FactorPlace::Inside(_)) => {
                panic!("factor id of a factor inside a nested factor, which has no labels of its own in this space")
            }
            None => panic!("{UNKNOWN_FACTOR}"),
        }
    }

    /// Returns where the factor with the key `key` is; `index` is its likely position.
    pub(crate) fn place(&self, index: usize, key: FactorKey) -> Option<FactorPlace> {
        let position_of = |key| self.keys.iter().position(|x| *x == key);
        if self.keys.get(index) == Some(&key) {
            return Some(FactorPlace::At(index));
        }
        if let Some(position) = position_of(key) {
            return Some(FactorPlace::At(position));
        }

        let (outer, _) = (self.nested.iter()).find(|(_, basis)| basis.space.place(index, key).is_some())?;
        position_of(*outer).map(FactorPlace::Inside)
    }

    /// Appends the factors of `other` at `positions`, with their keys.
    pub(crate) fn append(&mut self, other: &FactorSpace, positions: Range<usize>) {
        for (&key, factor) in other.keys[positions.clone()].iter().zip(&other.factors[positions]) {
            self.keys.push(key);
            self.factors.push(factor.clone());
            self.nested
                .extend((other.nested.iter()).filter(|(nested, _)| *nested == key).cloned());
        }
    }

    /// Returns the basis that the factor at `position` is made of, if it is a nested one.
    pub(crate) fn nested_basis(&self, position: usize) -> Option<&Arc<Basis<()>>> {
        (self.nested.iter())
            .find(|(key, _)| *key == self.keys[position])
            .map(|(_, basis)| basis)
    }

    /// Returns a copy of the space with factor `index` replaced by `labels` under the key `key`,
    /// and the handle of the new factor; all other factors keep their keys.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range or `labels` is empty.
    pub(crate) fn replace_factor<L: DynSubspaceElement>(
        &self,
        index: usize,
        labels: Vec<L>,
        key: FactorKey,
    ) -> (Self, FactorId<L>) {
        assert!(
            index < self.factors.len(),
            "factor {index} out of a space of {} factors",
            self.factors.len()
        );

        let mut factors = self.factors.clone();
        let mut keys = self.keys.clone();
        let mut nested = self.nested.clone();
        nested.retain(|(nested_key, _)| *nested_key != keys[index]);
        factors[index] = SubspaceBasis::new(labels);
        keys[index] = key;

        (Self { keys, factors, nested }, FactorId::new(index, key))
    }

    /// Returns the number of product states, the product of the factor sizes.
    pub fn size(&self) -> usize {
        self.factors.iter().map(SubspaceBasis::size).product()
    }

    /// Returns the labels of factor `id`, in order.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a factor of this space.
    pub fn factor_labels<T: DynSubspaceElement>(&self, id: FactorId<T>) -> impl ExactSizeIterator<Item = &T> {
        self.factors[self.position(id)]
            .elements()
            .iter()
            .map(move |label| id.cast_ref(label))
    }

    /// Returns the basis of the product states for which `filter` is true, partitioned into blocks
    /// by `key`.
    ///
    /// Blocks are ordered by key; states within a block keep the enumeration order of the product
    /// space (first factor varying fastest). States for which `filter` is false are not passed to
    /// `key`.
    pub fn select<K: Ord>(
        self: &Arc<Self>,
        mut filter: impl FnMut(ProductState) -> bool,
        mut key: impl FnMut(ProductState) -> K,
    ) -> Basis<K> {
        let mut grouped: BTreeMap<K, Vec<BasisElementIndices>> = BTreeMap::new();
        for indices in BasisElementIter::new(&self.factors) {
            let state = ProductState {
                space: self,
                indices: &indices,
            };
            if filter(state) {
                grouped.entry(key(state)).or_default().push(indices)
            }
        }

        let (blocks, elements) = into_blocks(grouped);
        Basis {
            space: Arc::clone(self),
            elements,
            combinations: None,
            blocks,
        }
    }

    /// Returns the basis of the product states for which `filter` is true, as a single block
    /// (if any state is selected) with the key `()`.
    pub fn select_unblocked(self: &Arc<Self>, filter: impl FnMut(ProductState) -> bool) -> Basis<()> {
        // a unit key is the point here: every state goes into the same block
        #[allow(clippy::unit_return_expecting_ord)]
        self.select(filter, |_| ())
    }
}

/// A block of a [`Basis`]: the consecutive states sharing one key.
#[derive(Clone, Debug)]
pub struct Block<K> {
    key: K,
    offset: usize,
    len: usize,
}

impl<K> Block<K> {
    /// Returns the key shared by the states of the block.
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Returns the index of the first state of the block in its basis.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the indices of the states of the block in its basis.
    pub fn range(&self) -> Range<usize> {
        self.offset..self.offset + self.len
    }

    /// Returns the number of states.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the block has no states; blocks of a [`Basis`] are never empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Returns the blocks of the states `grouped` by key and the states in the order of the blocks.
pub(crate) fn into_blocks<K, T>(grouped: BTreeMap<K, Vec<T>>) -> (Vec<Block<K>>, Vec<T>) {
    let mut states = vec![];
    let blocks = grouped
        .into_iter()
        .map(|(key, group)| {
            let (offset, len) = (states.len(), group.len());
            states.extend(group);

            Block { key, offset, len }
        })
        .collect();

    (blocks, states)
}

/// A basis of states of a [`FactorSpace`], partitioned into blocks by a key.
///
/// The states are either product states, selected by [`FactorSpace::select`], or combinations of
/// product states, created from another basis by [`Basis::combined`], [`Basis::symmetrised`] or
/// [`Basis::eigenstates`].
/// Operators are assembled in both alike. [`Basis::terms`] gives the product states a state
/// consists of; [`Basis::elements`] and [`Basis::element`] give the states themselves as product
/// states, so they panic for combinations.
///
/// States are indexed `0..len()` in block order, the states of a block are those of
/// [`Block::range`].
#[derive(Clone, Debug)]
pub struct Basis<K> {
    space: Arc<FactorSpace>,
    /// The product states, all states of the basis if there are no `combinations`.
    elements: Vec<BasisElementIndices>,
    /// The terms `(index in elements, coefficient)` of every state.
    combinations: Option<Vec<Combination>>,
    blocks: Vec<Block<K>>,
}

/// The terms `(index of a state, coefficient)` of a combination of states.
pub(crate) type Combination = Vec<(usize, f64)>;

impl<K> Basis<K> {
    /// Creates the basis of the combinations `grouped` by key of the product states `elements` of
    /// `space`.
    pub(crate) fn of_combinations(
        space: Arc<FactorSpace>,
        elements: Vec<BasisElementIndices>,
        grouped: BTreeMap<K, Vec<Combination>>,
    ) -> Self {
        let (blocks, combinations) = into_blocks(grouped);

        Self {
            space,
            elements,
            combinations: Some(combinations),
            blocks,
        }
    }

    /// Returns the basis of the same states in a single block.
    pub(crate) fn unblocked(&self) -> Basis<()> {
        let block = Block {
            key: (),
            offset: 0,
            len: self.len(),
        };

        Basis {
            space: Arc::clone(&self.space),
            elements: self.elements.clone(),
            combinations: self.combinations.clone(),
            blocks: if self.is_empty() { vec![] } else { vec![block] },
        }
    }

    /// Returns the factor space of the states.
    pub fn space(&self) -> &Arc<FactorSpace> {
        &self.space
    }

    /// Returns the blocks, ordered by key.
    pub fn blocks(&self) -> &[Block<K>] {
        &self.blocks
    }

    /// Returns the number of states.
    pub fn len(&self) -> usize {
        self.combinations.as_ref().map_or(self.elements.len(), Vec::len)
    }

    /// Returns `true` if the basis has no states.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the states, in basis order.
    ///
    /// # Panics
    ///
    /// Panics if the states are combinations of product states.
    pub fn elements(&self) -> impl ExactSizeIterator<Item = ProductState<'_>> + Clone {
        self.check_product_states();

        self.elements.iter().map(|indices| self.product_state(indices))
    }

    /// Returns the state `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()` or the states are combinations of product states.
    pub fn element(&self, index: usize) -> ProductState<'_> {
        self.check_index(index);
        self.check_product_states();

        self.product_state(&self.elements[index])
    }

    /// Returns the terms of state `index`: its product states and their coefficients. A product
    /// state has itself as the only term, with the coefficient `1`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    pub fn terms(&self, index: usize) -> impl Iterator<Item = (ProductState<'_>, f64)> {
        self.check_index(index);

        let (product, combination) = match &self.combinations {
            None => (Some((&self.elements[index], 1.0)), &[][..]),
            Some(combinations) => (None, &combinations[index][..]),
        };

        (product.into_iter())
            .chain(combination.iter().map(|&(i, coef)| (&self.elements[i], coef)))
            .map(|(indices, coef)| (self.product_state(indices), coef))
    }

    /// Returns the product states that the states are made of and, if the states are combinations,
    /// the terms of every state with indices into them.
    pub(crate) fn parts(&self) -> (&[BasisElementIndices], Option<&[Combination]>) {
        (&self.elements, self.combinations.as_deref())
    }

    /// Returns the terms of `Σ c |i⟩` for the pairs `(i, c)` of `terms`, where `|i⟩` are states of
    /// this basis, in the product states of [`Self::parts`].
    pub(crate) fn in_product_states(&self, terms: Combination) -> Combination {
        let Some(combinations) = &self.combinations else {
            return terms;
        };

        // states of a basis share product states, whose coefficients add up
        let mut sums = BTreeMap::new();
        for (i, c) in terms {
            for &(element, coef) in &combinations[i] {
                *sums.entry(element).or_insert(0.0) += c * coef;
            }
        }

        sums.into_iter().collect()
    }

    /// Returns the basis with the same blocks and the states replaced by `combinations` of the
    /// product states of [`Self::parts`].
    pub(crate) fn with_combinations(&self, combinations: Vec<Combination>) -> Self
    where
        K: Clone,
    {
        assert_eq!(combinations.len(), self.len(), "another number of states");

        Self {
            space: Arc::clone(&self.space),
            elements: self.elements.clone(),
            combinations: Some(combinations),
            blocks: self.blocks.clone(),
        }
    }

    /// Keeps only the states `i` with `kept[i]`, and the blocks that have any.
    pub(crate) fn retain(&mut self, kept: &[bool]) {
        assert_eq!(kept.len(), self.len(), "another number of states");

        let mut flags = kept.iter();
        let mut is_kept = || flags.next() == Some(&true);
        match &mut self.combinations {
            Some(combinations) => combinations.retain(|_| is_kept()),
            None => self.elements.retain(|_| is_kept()),
        }

        let mut offset = 0;
        self.blocks.retain_mut(|block| {
            let len = kept[block.range()].iter().filter(|&&x| x).count();
            (block.offset, block.len) = (offset, len);
            offset += len;

            len > 0
        });
    }

    fn product_state<'a>(&'a self, indices: &'a BasisElementIndices) -> ProductState<'a> {
        ProductState {
            space: &self.space,
            indices,
        }
    }

    fn check_product_states(&self) {
        assert!(
            self.combinations.is_none(),
            "combinations of product states read as product states"
        );
    }

    fn check_index(&self, index: usize) {
        assert!(index < self.len(), "state {index} out of a basis of {} states", self.len());
    }
}

/// A state of a basis used as the label of a factor ([`FactorSpace::push_basis`]): a product
/// state of the inner space, whose labels are read with the inner space's [`FactorId`]s.
///
/// Cloning is cheap (two reference counts), as labels are cloned for every matrix element of
/// [`factor_mel!`](crate::factor_mel). Two states are equal if they are the same product state
/// of the same inner space.
#[derive(Clone)]
pub struct InnerState {
    space: Arc<FactorSpace>,
    indices: Arc<BasisElementIndices>,
}

impl InnerState {
    /// Returns the inner space.
    pub fn space(&self) -> &Arc<FactorSpace> {
        &self.space
    }

    /// Returns the state as a product state of the inner space.
    pub fn product_state(&self) -> ProductState<'_> {
        ProductState {
            space: &self.space,
            indices: &self.indices,
        }
    }

    pub(crate) fn indices(&self) -> &BasisElementIndices {
        &self.indices
    }
}

impl<T: DynSubspaceElement> Index<FactorId<T>> for InnerState {
    type Output = T;

    fn index(&self, id: FactorId<T>) -> &Self::Output {
        self.product_state().label(id)
    }
}

impl PartialEq for InnerState {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.space, &other.space) && self.indices[..] == other.indices[..]
    }
}

impl fmt::Debug for InnerState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.product_state().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ElectronSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct NuclearSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Vibrational(i32);

    const ELECTRON: [ElectronSpin; 4] = [
        ElectronSpin(2, -2),
        ElectronSpin(2, 0),
        ElectronSpin(2, 2),
        ElectronSpin(0, 0),
    ];
    const NUCLEAR: [NuclearSpin; 2] = [NuclearSpin(1, -1), NuclearSpin(1, 1)];
    const VIBRATIONAL: [Vibrational; 3] = [Vibrational(0), Vibrational(1), Vibrational(2)];

    type Ids = (FactorId<ElectronSpin>, FactorId<NuclearSpin>, FactorId<Vibrational>);

    fn space() -> (Arc<FactorSpace>, Ids) {
        let mut space = FactorSpace::new();
        let e = space.push_factor(ELECTRON.to_vec());
        let n = space.push_factor(NUCLEAR.to_vec());
        let vib = space.push_factor(VIBRATIONAL.to_vec());

        (Arc::new(space), (e, n, vib))
    }

    #[test]
    fn test_factor_space() {
        let (space, (e, n, vib)) = space();

        assert_eq!(space.factors().len(), 3);
        assert_eq!(space.size(), 4 * 2 * 3);
        assert_eq!((e.index(), n.index(), vib.index()), (0, 1, 2));
        assert!(space.factor_labels(n).eq(&NUCLEAR));
    }

    #[test]
    fn test_select_blocks() {
        let (space, (e, n, vib)) = space();
        // total projection m_e + m_n odd, blocked by the vibrational level parity
        let basis = space.select(|s| (s[e].1 + s[n].1).rem_euclid(2) == 1, |s| s[vib].0 % 2);

        // reference: enumeration with the first factor fastest, filtered, stably sorted by key
        let mut expected = vec![];
        for (k, v) in VIBRATIONAL.iter().enumerate() {
            for (j, nu) in NUCLEAR.iter().enumerate() {
                for (i, el) in ELECTRON.iter().enumerate() {
                    if (el.1 + nu.1).rem_euclid(2) == 1 {
                        expected.push((v.0 % 2, [i, j, k]));
                    }
                }
            }
        }
        expected.sort_by_key(|(key, _)| *key);

        assert_eq!(basis.len(), expected.len());
        let keys: Vec<i32> = basis.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, [0, 1]);

        for block in basis.blocks() {
            let block_expected: Vec<[usize; 3]> =
                expected.iter().filter(|(key, _)| key == block.key()).map(|x| x.1).collect();
            let block_indices: Vec<&[usize]> = block.range().map(|i| basis.element(i).indices()).collect();

            assert_eq!(block_indices, block_expected, "key = {}", block.key());
            assert_eq!(block.len(), block_expected.len());
            assert!(!block.is_empty());
        }
        assert_eq!(basis.blocks()[0].offset(), 0);
        assert_eq!(basis.blocks()[1].offset(), basis.blocks()[0].len());

        for (index, (_, [i, j, k])) in expected.iter().enumerate() {
            assert_eq!(*basis.element(index).indices(), [*i, *j, *k], "index = {index}");
            assert_eq!(basis.element(index)[e], ELECTRON[*i], "index = {index}");
            assert_eq!(basis.element(index)[n], NUCLEAR[*j], "index = {index}");
            assert_eq!(basis.element(index)[vib], VIBRATIONAL[*k], "index = {index}");
        }

        let all: Vec<&[usize]> = basis.elements().map(ProductState::indices).collect();
        let all_expected: Vec<[usize; 3]> = expected.iter().map(|x| x.1).collect();
        assert_eq!(all, all_expected);
    }

    #[test]
    fn test_select_single_block() {
        let (space, _) = space();
        let basis = space.select_unblocked(|_| true);

        assert_eq!(basis.blocks().len(), 1);
        assert_eq!(basis.len(), space.size());
        // enumeration order, first factor fastest
        for (index, state) in basis.elements().enumerate() {
            assert_eq!(*state.indices(), [index % 4, (index / 4) % 2, index / 8], "index = {index}");
        }
    }

    #[test]
    fn test_select_empty() {
        let (space, _) = space();
        let basis = space.select_unblocked(|_| false);

        assert!(basis.is_empty());
        assert_eq!(basis.len(), 0);
        assert!(basis.blocks().is_empty());
        assert!(Arc::ptr_eq(basis.space(), &space));
    }

    #[test]
    #[should_panic(expected = "state 24 out of a basis of 24 states")]
    fn test_element_out_of_range() {
        let (space, _) = space();
        space.select_unblocked(|_| true).element(24);
    }

    /// A second space with the same layout, so a foreign id would read a valid factor of the
    /// right type if the space were not checked.
    fn other_space_ids() -> Ids {
        space().1
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_label_of_another_space() {
        let (space, _) = space();
        let (_, n, _) = other_space_ids();

        let _ = space.select_unblocked(|_| true).element(0)[n];
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_select_with_id_of_another_space() {
        let (space, _) = space();
        let (_, n, _) = other_space_ids();

        space.select_unblocked(|s| s[n].1 == 1);
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_factor_labels_of_another_space() {
        let (space, _) = space();
        let (_, n, _) = other_space_ids();

        let _ = space.factor_labels(n);
    }

    #[test]
    #[should_panic(expected = "0 size basis is not allowed")]
    fn test_empty_factor() {
        FactorSpace::new().push_factor::<Vibrational>(vec![]);
    }

    struct Nested {
        outer: Arc<FactorSpace>,
        e: FactorId<ElectronSpin>,
        n: FactorId<NuclearSpin>,
        spins: Basis<i32>,
        pair: FactorId<InnerState>,
        vib: FactorId<Vibrational>,
    }

    /// Outer space with the spin states of odd projection (blocked by `m_e`) of an inner space as
    /// one factor and the vibrational levels as another.
    fn nested() -> Nested {
        let mut inner = FactorSpace::new();
        let e = inner.push_factor(ELECTRON.to_vec());
        let n = inner.push_factor(NUCLEAR.to_vec());
        let spins = Arc::new(inner).select(|s| (s[e].1 + s[n].1).rem_euclid(2) == 1, |s| s[e].1);

        let mut outer = FactorSpace::new();
        let pair = outer.push_basis(&spins);
        let vib = outer.push_factor(VIBRATIONAL.to_vec());

        Nested {
            outer: Arc::new(outer),
            e,
            n,
            spins,
            pair,
            vib,
        }
    }

    #[test]
    fn test_basis_as_factor() {
        let Nested {
            outer,
            e,
            n,
            spins,
            pair,
            vib,
        } = nested();
        assert_eq!(outer.factor_labels(pair).len(), spins.len());

        // the inner labels are readable in selections of the outer space
        let basis = outer.select_unblocked(|s| s[pair][e].1 + s[pair][n].1 == 1 && s[vib].0 < 2);

        // reference: inner basis order fastest, then the vibrational levels
        let mut expected = vec![];
        for v in &VIBRATIONAL[..2] {
            for index in 0..spins.len() {
                if spins.element(index)[e].1 + spins.element(index)[n].1 == 1 {
                    expected.push((spins.element(index)[e], spins.element(index)[n], *v));
                }
            }
        }

        let actual: Vec<(ElectronSpin, NuclearSpin, Vibrational)> = (0..basis.len())
            .map(|index| {
                (
                    basis.element(index)[pair][e],
                    basis.element(index)[pair][n],
                    basis.element(index)[vib],
                )
            })
            .collect();
        assert_eq!(actual, expected);

        // equal if the same state of the same inner space
        let label = |index| basis.element(index)[pair].clone();
        assert_eq!(label(0), label(0));
        assert_ne!(label(0), label(1));
        let other = nested();
        let first =
            |outer: &Arc<FactorSpace>, pair: FactorId<InnerState>| outer.select_unblocked(|_| true).element(0)[pair].clone();
        assert_eq!(
            first(&outer, pair).product_state().indices(),
            first(&other.outer, other.pair).product_state().indices()
        );
        assert_ne!(first(&outer, pair), first(&other.outer, other.pair));

        assert_eq!(
            format!("{:?}", label(0)),
            format!("[{:?}, {:?}]", expected[0].0, expected[0].1)
        );
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_inner_label_of_another_space() {
        let Nested { outer, pair, .. } = nested();
        let Nested { n, .. } = nested();

        let _ = outer.select_unblocked(|_| true).element(0)[pair][n];
    }
}
