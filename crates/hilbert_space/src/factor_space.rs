//! Factor spaces and the blocked bases selected from them.
//!
//! A [`FactorSpace`] is an ordered list of factors, each a list of labelled states of an arbitrary
//! type; [`FactorSpace::push_factor`] returns a typed [`FactorId`] for reading the labels. A
//! [`Basis`] is a selection of product states of a factor space, partitioned into [`Block`]s by a
//! key (e.g. conserved quantum numbers). Its states are ordered by block key and, within a
//! block, in enumeration order of the product space, with the first factor varying fastest.

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::ops::Index;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

use crate::cast_variant;
use crate::space::{
    BasisElementIndices,
    DynSubspaceElement,
    SpaceElement,
    SubspaceBasis,
    SubspaceBasisOf,
    SubspaceElement,
    for_each_element,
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

/// Panics unless the factor at `index` of a space with factor keys `keys` has the key `key`.
pub(crate) fn check_factor(keys: &[FactorKey], index: usize, key: FactorKey) {
    assert!(
        keys.get(index) == Some(&key),
        "factor id of another factor space or of a replaced factor"
    );
}

/// A typed handle to a factor of a [`FactorSpace`] whose labels have type `T`.
///
/// A handle is valid for the space that created it and for spaces derived from it by
/// transforming *other* factors; using it with any other space, or after its own factor was
/// replaced, panics.
pub struct FactorId<T> {
    index: usize,
    key: FactorKey,
    phantom: PhantomData<fn() -> T>,
}

impl<T> FactorId<T> {
    /// Returns the position of the factor in its space.
    pub fn index(self) -> usize {
        self.index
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
    /// Returns the position of the factor in its space.
    pub fn index(self) -> usize {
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

/// The labels of one product state of a [`FactorSpace`], read with the space's [`FactorId`]s;
/// given to the filter and key of [`FactorSpace::select`].
#[derive(Clone, Copy, Debug)]
pub struct ProductLabels<'a> {
    keys: &'a [FactorKey],
    element: SpaceElement<'a>,
}

impl<T: DynSubspaceElement> Index<FactorId<T>> for ProductLabels<'_> {
    type Output = T;

    fn index(&self, id: FactorId<T>) -> &Self::Output {
        check_factor(self.keys, id.index, id.key);

        cast_variant!(self.element.state(id.index), T)
    }
}

/// An ordered list of factors, the product of which is the space bases are selected from.
///
/// Every factor has a unique key, which its [`FactorId`] and the operators acting on it check. A
/// space is built once and then shared (e.g. behind an [`Arc`]); it is not [`Clone`], so a
/// modified copy can never share keys with it, except through
/// [`FactorSpace::transformed`](crate::factor_transform), which keeps the keys of the untouched
/// factors on purpose.
#[derive(Debug, Default)]
pub struct FactorSpace {
    keys: Vec<FactorKey>,
    factors: Vec<SubspaceBasis>,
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
        let (factor, _) = SubspaceBasisOf::new(labels).forget();
        let key = FactorKey::next();
        self.factors.push(factor);
        self.keys.push(key);

        FactorId {
            index: self.factors.len() - 1,
            key,
            phantom: PhantomData,
        }
    }

    /// Returns the factors in order.
    pub fn factors(&self) -> &[SubspaceBasis] {
        &self.factors
    }

    pub(crate) fn keys(&self) -> &[FactorKey] {
        &self.keys
    }

    /// Returns a copy of the space with factor `index` replaced by `labels` under the key `key`,
    /// and the handle of the new factor; all other factors keep their keys.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range or `labels` is empty.
    #[cfg(feature = "faer")]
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

        let (factor, _) = SubspaceBasisOf::new(labels).forget();

        let mut factors = self.factors.clone();
        let mut keys = self.keys.clone();
        factors[index] = factor;
        keys[index] = key;

        let id = FactorId {
            index,
            key,
            phantom: PhantomData,
        };

        (Self { keys, factors }, id)
    }

    /// Returns the number of product states, the product of the factor sizes.
    pub fn size(&self) -> usize {
        self.factors.iter().map(SubspaceBasis::size).product()
    }

    /// Returns the label of factor `id` in the product state with factor indices `indices`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a factor of this space, or `indices` are not indices of its factors.
    pub fn label<'a, T: DynSubspaceElement>(&'a self, indices: &BasisElementIndices, id: FactorId<T>) -> &'a T {
        check_factor(&self.keys, id.index, id.key);

        cast_variant!(self.factors[id.index].elements()[indices[id.index]], T)
    }

    /// Returns the basis of the product states for which `filter` is true, partitioned into blocks
    /// by `key`.
    ///
    /// Blocks are ordered by key; states within a block keep the enumeration order of the product
    /// space (first factor varying fastest). States for which `filter` is false are not passed to
    /// `key`.
    pub fn select<K: Ord>(
        self: &Arc<Self>,
        mut filter: impl FnMut(ProductLabels) -> bool,
        mut key: impl FnMut(ProductLabels) -> K,
    ) -> Basis<K> {
        let mut grouped: BTreeMap<K, Vec<BasisElementIndices>> = BTreeMap::new();
        for_each_element(&self.factors, |indices, element| {
            let labels = ProductLabels {
                keys: &self.keys,
                element,
            };
            if filter(labels) {
                grouped.entry(key(labels)).or_default().push(indices)
            }
        });

        let mut offset = 0;
        let blocks = grouped
            .into_iter()
            .map(|(key, elements)| {
                let block = Block { key, offset, elements };
                offset += block.len();

                block
            })
            .collect();

        Basis {
            space: Arc::clone(self),
            blocks,
        }
    }

    /// Returns the basis of the product states for which `filter` is true, as a single block
    /// (if any state is selected) with the key `()`.
    pub fn select_unblocked(self: &Arc<Self>, filter: impl FnMut(ProductLabels) -> bool) -> Basis<()> {
        // a unit key is the point here: every state goes into the same block
        #[allow(clippy::unit_return_expecting_ord)]
        self.select(filter, |_| ())
    }
}

/// A block of a [`Basis`]: the selected states sharing one key.
#[derive(Clone, Debug)]
pub struct Block<K> {
    key: K,
    offset: usize,
    elements: Vec<BasisElementIndices>,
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

    /// Returns the factor indices of the states, in basis order.
    pub fn elements(&self) -> &[BasisElementIndices] {
        &self.elements
    }

    /// Returns the number of states.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Returns `true` if the block has no states; blocks of a [`Basis`] are never empty.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }
}

/// A basis of product states selected from a [`FactorSpace`], partitioned into blocks by a key.
///
/// States are indexed `0..len()` in block order; block `b` holds the indices
/// `offset..offset + len` of [`Block::offset`] and [`Block::len`].
#[derive(Clone, Debug)]
pub struct Basis<K> {
    space: Arc<FactorSpace>,
    blocks: Vec<Block<K>>,
}

impl<K> Basis<K> {
    /// Returns the factor space the states are selected from.
    pub fn space(&self) -> &Arc<FactorSpace> {
        &self.space
    }

    /// Returns the blocks, ordered by key.
    pub fn blocks(&self) -> &[Block<K>] {
        &self.blocks
    }

    /// Returns the number of states.
    pub fn len(&self) -> usize {
        self.blocks.last().map_or(0, |b| b.offset + b.len())
    }

    /// Returns `true` if the basis has no states.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the factor indices of every state, in basis order.
    pub fn elements(&self) -> impl Iterator<Item = &BasisElementIndices> {
        self.blocks.iter().flat_map(|b| &b.elements)
    }

    /// Returns the factor indices of state `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    pub fn element(&self, index: usize) -> &BasisElementIndices {
        assert!(index < self.len(), "state {index} out of a basis of {} states", self.len());

        let block = &self.blocks[self.blocks.partition_point(|b| b.offset <= index) - 1];
        &block.elements[index - block.offset]
    }
}

impl<K, T: DynSubspaceElement> Index<(usize, FactorId<T>)> for Basis<K> {
    type Output = T;

    fn index(&self, (index, id): (usize, FactorId<T>)) -> &Self::Output {
        self.space.label(self.element(index), id)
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
            let block_indices: Vec<&[usize]> = block.elements().iter().map(|x| &**x).collect();

            assert_eq!(block_indices, block_expected, "key = {}", block.key());
            assert_eq!(block.len(), block_expected.len());
            assert!(!block.is_empty());
        }
        assert_eq!(basis.blocks()[0].offset(), 0);
        assert_eq!(basis.blocks()[1].offset(), basis.blocks()[0].len());

        for (index, (_, [i, j, k])) in expected.iter().enumerate() {
            assert_eq!(&**basis.element(index), [*i, *j, *k], "index = {index}");
            assert_eq!(basis[(index, e)], ELECTRON[*i], "index = {index}");
            assert_eq!(basis[(index, n)], NUCLEAR[*j], "index = {index}");
            assert_eq!(basis[(index, vib)], VIBRATIONAL[*k], "index = {index}");
        }

        let all: Vec<&[usize]> = basis.elements().map(|x| &**x).collect();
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
        for (index, indices) in basis.elements().enumerate() {
            assert_eq!(&**indices, [index % 4, (index / 4) % 2, index / 8], "index = {index}");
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

        let _ = space.select_unblocked(|_| true)[(0, n)];
    }

    #[test]
    #[should_panic(expected = "factor id of another factor space or of a replaced factor")]
    fn test_select_with_id_of_another_space() {
        let (space, _) = space();
        let (_, n, _) = other_space_ids();

        space.select_unblocked(|s| s[n].1 == 1);
    }

    #[test]
    #[should_panic(expected = "0 size basis is not allowed")]
    fn test_empty_factor() {
        FactorSpace::new().push_factor::<Vibrational>(vec![]);
    }
}
