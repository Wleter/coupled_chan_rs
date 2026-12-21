//! Type-erased factor states and the enumeration of product states, the storage under
//! [`FactorSpace`](crate::factor_space::FactorSpace).

use downcast_rs::{
    DowncastSync,
    impl_downcast,
};
use dyn_clone::DynClone;
use std::fmt::Debug;
use std::ops::Deref;

/// A type that can label the states of a factor; implemented for every
/// `Clone + Debug + Send + Sync + 'static` type.
pub trait DynSubspaceElement: DynClone + Debug + DowncastSync {}
impl_downcast!(sync DynSubspaceElement);
dyn_clone::clone_trait_object!(DynSubspaceElement);

impl<T: Clone + Debug + Send + Sync + 'static> DynSubspaceElement for T {}

/// A type-erased label of one state of a factor; read it back with `downcast_ref` or a typed
/// handle.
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

/// The type-erased labels of the states of one factor.
#[derive(Clone, Debug)]
pub struct SubspaceBasis {
    basis: Vec<SubspaceElement>,
}

impl SubspaceBasis {
    /// Creates a factor with the states `labels`.
    ///
    /// # Panics
    ///
    /// Panics if `labels` is empty.
    pub(crate) fn new<T: DynSubspaceElement>(labels: Vec<T>) -> Self {
        assert!(!labels.is_empty(), "0 size basis is not allowed");

        Self {
            basis: labels.into_iter().map(|x| SubspaceElement(Box::new(x))).collect(),
        }
    }

    /// Returns the labels of the states.
    pub fn elements(&self) -> &[SubspaceElement] {
        &self.basis
    }

    /// Returns the number of states.
    pub fn size(&self) -> usize {
        self.basis.len()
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

/// The states of one product state during [`for_each_element`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpaceElement<'a>(&'a [&'a SubspaceElement]);

impl<'a> SpaceElement<'a> {
    /// Returns the state of the subspace at position `index`.
    pub(crate) fn state(&self, index: usize) -> &'a SubspaceElement {
        self.0[index]
    }
}

/// The index of the state in every factor of one product state.
#[derive(Clone, Debug)]
pub struct BasisElementIndices(Vec<usize>);

impl BasisElementIndices {
    pub(crate) fn new(indices: Vec<usize>) -> Self {
        Self(indices)
    }
}

impl Deref for BasisElementIndices {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Mixed-radix enumeration of the product states of a list of subspaces, the first one varying
/// fastest.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast_variant;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct NuclearSpin(u32, i32);

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Vibrational(i32);

    const NUCLEAR: [NuclearSpin; 2] = [NuclearSpin(1, -1), NuclearSpin(1, 1)];
    const VIBRATIONAL: [Vibrational; 3] = [Vibrational(0), Vibrational(1), Vibrational(2)];

    #[test]
    fn test_enumeration_order() {
        let subspaces = [SubspaceBasis::new(NUCLEAR.to_vec()), SubspaceBasis::new(VIBRATIONAL.to_vec())];

        let mut k = 0;
        for_each_element(&subspaces, |indices, element| {
            // mixed radix with the first subspace varying fastest
            let expected = [k % 2, k / 2];
            assert_eq!(*indices, expected, "k = {k}");
            assert_eq!(*cast_variant!(element.state(0), NuclearSpin), NUCLEAR[expected[0]]);
            assert_eq!(*cast_variant!(element.state(1), Vibrational), VIBRATIONAL[expected[1]]);

            k += 1;
        });

        assert_eq!(k, 6);
    }

    #[test]
    fn test_subspace_basis() {
        let subspace = SubspaceBasis::new(NUCLEAR.to_vec());

        assert_eq!(subspace.size(), 2);
        assert_eq!(*cast_variant!(subspace.elements()[1], NuclearSpin), NUCLEAR[1]);
        assert_eq!(format!("{:?}", subspace.elements()[1]), "NuclearSpin(1, 1)");
    }

    #[test]
    #[should_panic(expected = "0 size basis is not allowed")]
    fn test_empty_subspace() {
        SubspaceBasis::new::<Vibrational>(vec![]);
    }

    #[test]
    #[should_panic(expected = "Could not downcast value to `i32`")]
    fn test_wrong_type() {
        let subspace = SubspaceBasis::new(NUCLEAR.to_vec());

        cast_variant!(subspace.elements()[0], i32);
    }
}
