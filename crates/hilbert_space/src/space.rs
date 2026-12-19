use downcast_rs::{
    DowncastSync,
    impl_downcast,
};
use dyn_clone::DynClone;
use std::fmt::{
    Debug,
    Display,
};
use std::marker::PhantomData;
use std::ops::{
    Deref,
    Index,
};

use crate::cast_variant;

pub trait DynSubspaceElement: DynClone + Debug + DowncastSync {}
impl_downcast!(sync DynSubspaceElement);
dyn_clone::clone_trait_object!(DynSubspaceElement);

impl<T: Clone + Debug + Send + Sync + 'static> DynSubspaceElement for T {}

#[derive(Clone)]
pub struct SubspaceElement(Box<dyn DynSubspaceElement>);

impl Debug for SubspaceElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl Deref for SubspaceElement {
    type Target = Box<dyn DynSubspaceElement>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Id(pub usize);

pub struct BasisId<Type>(pub Id, PhantomData<Type>);

impl<Type> BasisId<Type> {
    pub fn new(id: usize) -> Self {
        Self(Id(id), PhantomData)
    }
}

impl<Type: DynSubspaceElement + Clone> BasisId<Type> {
    pub fn cast(self, element: &SubspaceElement) -> Type {
        cast_variant!(element, Type).clone()
    }
}

impl<Type> Eq for BasisId<Type> {}
impl<Type> PartialEq for BasisId<Type> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}
impl<Type> Debug for BasisId<Type> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BasisId").field(&self.0).field(&self.1).finish()
    }
}
impl<Type> Copy for BasisId<Type> {}
impl<Type> Clone for BasisId<Type> {
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Debug)]
pub struct SubspaceBasisOf<Type> {
    basis: Vec<SubspaceElement>,
    id: BasisId<Type>,
}

impl<Type: DynSubspaceElement> SubspaceBasisOf<Type> {
    pub fn new(basis: Vec<Type>) -> Self {
        assert!(!basis.is_empty(), "0 size basis is not allowed");

        let basis = basis.into_iter().map(|x| SubspaceElement(Box::new(x))).collect();

        Self {
            basis,
            id: BasisId::new(0),
        }
    }

    pub fn forget(self) -> (SubspaceBasis, BasisId<Type>) {
        let basis = SubspaceBasis { basis: self.basis };

        (basis, self.id)
    }
}

#[derive(Clone, Debug)]
pub struct SubspaceBasis {
    basis: Vec<SubspaceElement>,
}

impl SubspaceBasis {
    pub fn elements(&self) -> &[SubspaceElement] {
        &self.basis
    }

    pub fn size(&self) -> usize {
        self.basis.len()
    }
}

#[derive(Clone, Debug, Default)]
pub struct SpaceBasis(Vec<SubspaceBasis>);

impl SpaceBasis {
    pub fn size(&self) -> usize {
        self.0.iter().fold(1, |acc, s| acc * s.size())
    }

    pub fn subspaces_len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn subspaces(&self) -> &[SubspaceBasis] {
        &self.0
    }

    pub fn push_subspace<T: DynSubspaceElement>(&mut self, mut state: SubspaceBasisOf<T>) -> BasisId<T> {
        let id = BasisId::new(self.0.len());
        state.id = id;

        let (state, id) = state.forget();

        self.0.push(state);
        id
    }

    pub fn get_filtered_basis(&self, f: impl Fn(SpaceElement) -> bool) -> BasisElements {
        let mut filtered = Vec::new();
        for_each_element(&self.0, |indices, element| {
            if f(element) {
                filtered.push(indices)
            }
        });

        BasisElements {
            basis: self.clone(),
            elements_indices: filtered,
        }
    }

    pub fn get_basis(&self) -> BasisElements {
        BasisElements {
            basis: self.clone(),
            elements_indices: BasisElementIter::new(&self.0).collect(),
        }
    }
}

/// Calls `f` with the indices and the states of every product state of `subspaces`, in
/// enumeration order (first subspace varying fastest).
pub(crate) fn for_each_element(subspaces: &[SubspaceBasis], mut f: impl FnMut(BasisElementIndices, SpaceElement)) {
    let mut states: Vec<&SubspaceElement> = subspaces.iter().map(|s| &s.basis[0]).collect();

    for indices in BasisElementIter::new(subspaces) {
        for ((state, &index), subspace) in states.iter_mut().zip(indices.iter()).zip(subspaces) {
            *state = &subspace.basis[index];
        }

        f(indices, SpaceElement(&states));
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpaceElement<'a>(&'a [&'a SubspaceElement]);

impl<'a> SpaceElement<'a> {
    /// Returns the state of the subspace at position `index`.
    pub(crate) fn state(&self, index: usize) -> &'a SubspaceElement {
        self.0[index]
    }
}

impl<'a, T: DynSubspaceElement> Index<BasisId<T>> for SpaceElement<'a> {
    type Output = T;

    fn index(&self, id: BasisId<T>) -> &Self::Output {
        cast_variant!(self.0[id.0.0], T)
    }
}

#[derive(Clone, Debug)]
pub struct BasisElementIndices(Vec<usize>);

impl BasisElementIndices {
    #[cfg(feature = "faer")]
    pub(crate) fn new(indices: Vec<usize>) -> Self {
        Self(indices)
    }

    pub fn index<'a, T: DynSubspaceElement>(&'a self, id: BasisId<T>, basis: &'a SpaceBasis) -> &'a T {
        let basis_subspace = &basis.0[id.0.0];
        let subspace_index = self.0[id.0.0];

        cast_variant!(basis_subspace.basis[subspace_index], T)
    }
}

impl Deref for BasisElementIndices {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

struct BasisElementIter {
    basis_sizes: Vec<usize>,
    current_index: usize,
    current: BasisElementIndices,
    size: usize,
}

impl BasisElementIter {
    fn new(subspaces: &[SubspaceBasis]) -> Self {
        let basis_sizes: Vec<usize> = subspaces.iter().map(|x| x.size()).collect();

        Self {
            size: basis_sizes.iter().product(),
            current: BasisElementIndices(vec![0; basis_sizes.len()]),
            basis_sizes,
            current_index: 0,
        }
    }
}

impl Iterator for BasisElementIter {
    type Item = BasisElementIndices;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_index >= self.size {
            return None;
        }

        let mut current_index = self.current_index;
        for (curr, size) in self.current.0.iter_mut().zip(self.basis_sizes.iter()) {
            *curr = current_index % size;
            current_index /= size
        }

        self.current_index += 1;
        Some(self.current.clone())
    }
}

#[derive(Clone)]
pub struct BasisElements {
    pub basis: SpaceBasis,
    pub elements_indices: Vec<BasisElementIndices>,
}

impl BasisElements {
    pub fn as_ref<'a>(&'a self) -> BasisElementsRef<'a> {
        BasisElementsRef {
            basis: &self.basis,
            elements_indices: &self.elements_indices,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.as_ref().is_empty()
    }

    pub fn len(&self) -> usize {
        self.as_ref().len()
    }

    pub fn indices_iter(&self) -> impl Iterator<Item = usize> {
        0..self.len()
    }
}

impl<'a> Index<(usize, Id)> for BasisElementsRef<'a> {
    type Output = SubspaceElement;

    fn index(&self, (index, id): (usize, Id)) -> &'a Self::Output {
        self.subspace_element(index, id)
    }
}

impl<T: DynSubspaceElement> Index<(usize, BasisId<T>)> for BasisElementsRef<'_> {
    type Output = T;

    fn index(&self, (index, id): (usize, BasisId<T>)) -> &Self::Output {
        cast_variant!(self.subspace_element(index, id.0), T)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BasisElementsRef<'a> {
    pub basis: &'a SpaceBasis,
    pub elements_indices: &'a [BasisElementIndices],
}

impl BasisElementsRef<'_> {
    pub fn as_ref(&self) -> Self {
        *self
    }

    pub fn is_empty(&self) -> bool {
        self.elements_indices.is_empty()
    }

    pub fn len(&self) -> usize {
        self.elements_indices.len()
    }

    pub fn indices_iter(&self) -> impl Iterator<Item = usize> {
        0..self.len()
    }
}

impl<'a> BasisElementsRef<'a> {
    /// Returns the state of subspace `id` in the product state `index`.
    fn subspace_element(self, index: usize, id: Id) -> &'a SubspaceElement {
        let subspace_index = self.elements_indices[index][id.0];

        &self.basis.0[id.0].basis[subspace_index]
    }

    /// Writes the product state with the given subspace indices as `|state> ` per subspace.
    fn fmt_element(self, f: &mut std::fmt::Formatter<'_>, indices: &BasisElementIndices) -> std::fmt::Result {
        for (&index, b) in indices.iter().zip(self.basis.0.iter()) {
            write!(f, "|{:?} > ", b.basis[index])?
        }

        Ok(())
    }
}

impl Index<(usize, Id)> for BasisElements {
    type Output = SubspaceElement;

    fn index(&self, (index, id): (usize, Id)) -> &Self::Output {
        self.as_ref().subspace_element(index, id)
    }
}

impl<T: DynSubspaceElement> Index<(usize, BasisId<T>)> for BasisElements {
    type Output = T;

    fn index(&self, (index, id): (usize, BasisId<T>)) -> &Self::Output {
        cast_variant!(self.as_ref().subspace_element(index, id.0), T)
    }
}

impl Display for BasisElements {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for indices in &self.elements_indices {
            self.as_ref().fmt_element(f, indices)?;
            writeln!(f)?
        }

        Ok(())
    }
}

impl Debug for BasisElements {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for indices in &self.elements_indices {
            writeln!(f)?;
            self.as_ref().fmt_element(f, indices)?
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct ElectronSpin(u32, i32);

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct NuclearSpin(u32, i32);

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Vibrational(i32);

    #[test]
    fn test_space() {
        let mut basis = SpaceBasis::default();

        let e_basis = SubspaceBasisOf::new(vec![
            ElectronSpin(2, -2),
            ElectronSpin(2, 0),
            ElectronSpin(2, 2),
            ElectronSpin(0, 0),
        ]);
        let e_id = basis.push_subspace(e_basis);

        let nuclear = SubspaceBasisOf::new(vec![NuclearSpin(1, -1), NuclearSpin(1, 1)]);
        let n_id = basis.push_subspace(nuclear);

        let vib = SubspaceBasisOf::new(vec![Vibrational(-1), Vibrational(-2)]);
        let vib_id = basis.push_subspace(vib);

        assert_eq!(basis.size(), 4 * 2 * 2);
        let basis_elements = basis.get_basis();
        assert_eq!(basis_elements.len(), 4 * 2 * 2);

        assert_eq!(basis_elements[(0, e_id)], ElectronSpin(2, -2));
        assert_eq!(basis_elements[(0, n_id)], NuclearSpin(1, -1));
        assert_eq!(basis_elements[(0, vib_id)], Vibrational(-1));

        assert_eq!(basis_elements[(1, e_id)], ElectronSpin(2, 0));
        assert_eq!(basis_elements[(1, n_id)], NuclearSpin(1, -1));
        assert_eq!(basis_elements[(1, vib_id)], Vibrational(-1));

        assert_eq!(basis_elements[(4, e_id)], ElectronSpin(2, -2));
        assert_eq!(basis_elements[(4, n_id)], NuclearSpin(1, 1));
        assert_eq!(basis_elements[(4, vib_id)], Vibrational(-1));

        assert_eq!(basis_elements[(5, e_id)], ElectronSpin(2, 0));
        assert_eq!(basis_elements[(5, n_id)], NuclearSpin(1, 1));
        assert_eq!(basis_elements[(5, vib_id)], Vibrational(-1));

        assert_eq!(basis_elements[(8, e_id)], ElectronSpin(2, -2));
        assert_eq!(basis_elements[(8, n_id)], NuclearSpin(1, -1));
        assert_eq!(basis_elements[(8, vib_id)], Vibrational(-2));
    }

    const ELECTRON: [ElectronSpin; 4] = [
        ElectronSpin(2, -2),
        ElectronSpin(2, 0),
        ElectronSpin(2, 2),
        ElectronSpin(0, 0),
    ];
    const NUCLEAR: [NuclearSpin; 2] = [NuclearSpin(1, -1), NuclearSpin(1, 1)];
    const VIBRATIONAL: [Vibrational; 2] = [Vibrational(-1), Vibrational(-2)];

    type Ids = (BasisId<ElectronSpin>, BasisId<NuclearSpin>, BasisId<Vibrational>);

    fn space_basis() -> (SpaceBasis, Ids) {
        let mut basis = SpaceBasis::default();

        let e_id = basis.push_subspace(SubspaceBasisOf::new(ELECTRON.to_vec()));
        let n_id = basis.push_subspace(SubspaceBasisOf::new(NUCLEAR.to_vec()));
        let vib_id = basis.push_subspace(SubspaceBasisOf::new(VIBRATIONAL.to_vec()));

        (basis, (e_id, n_id, vib_id))
    }

    #[test]
    fn test_basis_order() {
        let (basis, (e_id, n_id, vib_id)) = space_basis();
        assert_eq!(basis.subspaces_len(), 3);

        let elements = basis.get_basis();
        assert_eq!(elements.len(), basis.size());

        // mixed radix with the first pushed subspace varying fastest
        for k in elements.indices_iter() {
            let indices = [k % 4, (k / 4) % 2, k / 8];
            assert_eq!(*elements.elements_indices[k], indices, "k = {k}");

            assert_eq!(elements[(k, e_id)], ELECTRON[indices[0]], "k = {k}");
            assert_eq!(elements[(k, n_id)], NUCLEAR[indices[1]], "k = {k}");
            assert_eq!(elements[(k, vib_id)], VIBRATIONAL[indices[2]], "k = {k}");
        }
    }

    #[test]
    fn test_indexing_paths() {
        let (basis, (e_id, n_id, _)) = space_basis();
        let elements = basis.get_basis();
        let elements_ref = elements.as_ref();
        assert_eq!(elements_ref.len(), elements.len());

        for k in elements.indices_iter() {
            let expected = elements[(k, n_id)];

            assert_eq!(elements_ref[(k, n_id)], expected);
            assert_eq!(*elements.elements_indices[k].index(n_id, &elements.basis), expected);
            assert_eq!(*cast_variant!(elements[(k, n_id.0)], NuclearSpin), expected);
            assert_eq!(*cast_variant!(elements_ref[(k, n_id.0)], NuclearSpin), expected);
            assert_eq!(e_id.cast(&elements[(k, e_id.0)]), elements[(k, e_id)]);
        }
    }

    #[test]
    fn test_filtered_basis() {
        let (basis, (e_id, n_id, _)) = space_basis();

        let elements = basis.get_filtered_basis(|s| s[e_id].1 + s[n_id].1 == 1);
        let indices: Vec<&[usize]> = elements.elements_indices.iter().map(|x| &**x).collect();
        let expected: [&[usize]; 6] = [&[2, 0, 0], &[1, 1, 0], &[3, 1, 0], &[2, 0, 1], &[1, 1, 1], &[3, 1, 1]];
        assert_eq!(indices, expected);

        let all = basis.get_filtered_basis(|_| true);
        let indices: Vec<&[usize]> = all.elements_indices.iter().map(|x| &**x).collect();
        let full = basis.get_basis();
        let expected: Vec<&[usize]> = full.elements_indices.iter().map(|x| &**x).collect();
        assert_eq!(indices, expected);

        let none = basis.get_filtered_basis(|_| false);
        assert!(none.is_empty());
        assert!(none.as_ref().is_empty());
    }

    #[test]
    fn test_formatting() {
        let mut basis = SpaceBasis::default();
        basis.push_subspace(SubspaceBasisOf::new(vec![ElectronSpin(1, -1), ElectronSpin(1, 1)]));
        basis.push_subspace(SubspaceBasisOf::new(vec![Vibrational(0)]));
        let elements = basis.get_basis();

        assert_eq!(
            format!("{elements}"),
            "|ElectronSpin(1, -1) > |Vibrational(0) > \n|ElectronSpin(1, 1) > |Vibrational(0) > \n"
        );
        assert_eq!(
            format!("{elements:?}"),
            "\n|ElectronSpin(1, -1) > |Vibrational(0) > \n|ElectronSpin(1, 1) > |Vibrational(0) > "
        );
    }

    #[test]
    fn test_subspace_basis() {
        let (subspace, _) = SubspaceBasisOf::new(NUCLEAR.to_vec()).forget();

        assert_eq!(subspace.size(), 2);
        assert_eq!(*cast_variant!(subspace.elements()[1], NuclearSpin), NUCLEAR[1]);
    }

    #[test]
    #[should_panic(expected = "0 size basis is not allowed")]
    fn test_empty_subspace() {
        SubspaceBasisOf::<Vibrational>::new(vec![]);
    }

    #[test]
    #[should_panic(expected = "Could not downcast value to `hilbert_space::space::tests::NuclearSpin`")]
    fn test_wrong_id_type() {
        let (basis, _) = space_basis();
        let elements = basis.get_basis();

        let _ = elements[(0, BasisId::<NuclearSpin>::new(0))];
    }
}
