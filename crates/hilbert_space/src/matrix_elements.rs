use crate::operator::Operator;
use crate::space::{
    BasisElementIndices,
    BasisElementsRef,
    Id,
    SubspaceBasis,
    SubspaceElement,
};
use cc_matrix_utils::{
    MatrixCreation,
    MatrixLike,
};
use num_traits::Zero;

use crate::operator::Braket;

pub fn get_mel<'a, const N: usize, F, E>(
    elements: &'a BasisElementsRef<'a>,
    action_subspaces: [Id; N],
    mut mat_element: F,
) -> impl FnMut(usize, usize) -> E + 'a
where
    F: FnMut([Braket<&'a SubspaceElement>; N]) -> E + 'a,
    E: Zero,
{
    let action_indices = action_subspaces.map(|x| x.0);

    let subspaces_len = elements.basis.subspaces_len();
    for subspace_id in action_indices {
        assert!(subspace_id < subspaces_len, "Action subspace ID is larger than subspace size")
    }

    let spectator_keys = spectator_keys(elements.basis.subspaces(), elements.elements_indices, &action_indices);

    move |i, j| {
        if spectator_keys[i] != spectator_keys[j] {
            return E::zero();
        }

        let brakets = action_subspaces.map(|index| Braket::new(&elements[(i, index)], &elements[(j, index)]));

        mat_element(brakets)
    }
}

pub fn get_diagonal_mel<'a, const N: usize, F, E>(
    elements: &'a BasisElementsRef<'a>,
    action_subspaces: [Id; N],
    mut mat_element: F,
) -> impl FnMut(usize, usize) -> E + 'a
where
    F: FnMut([&'a SubspaceElement; N]) -> E + 'a,
    E: Zero,
{
    let action_indices = action_subspaces.map(|x| x.0);

    let subspaces_len = elements.basis.subspaces_len();
    for subspace_id in action_indices {
        assert!(subspace_id < subspaces_len, "Action subspace ID is larger than subspace size")
    }

    move |i, j| {
        if i != j {
            return E::zero();
        }

        let states = action_subspaces.map(|index| &elements[(i, index)]);
        mat_element(states)
    }
}

pub fn get_transform_mel<'a, const N: usize, const M: usize, F, E>(
    elements: &'a BasisElementsRef<'a>,
    elements_transform: &'a BasisElementsRef<'a>,
    subspaces: [Id; N],
    subspaces_transform: [Id; M],
    mut mat_element: F,
) -> impl FnMut(usize, usize) -> E + 'a
where
    F: FnMut([&'a SubspaceElement; N], [&'a SubspaceElement; M]) -> E + 'a,
    E: Zero,
{
    let indices = subspaces.map(|x| x.0);
    let indices_transform = subspaces_transform.map(|x| x.0);

    assert!(
        covers_all_subspaces(&indices, elements.basis.subspaces_len()),
        "Subspaces do not cover whole basis"
    );
    assert!(
        covers_all_subspaces(&indices_transform, elements_transform.basis.subspaces_len()),
        "Transformed subspaces do not cover whole transformed basis"
    );

    move |i, j| {
        let elements_i = subspaces_transform.map(|index| &elements_transform[(i, index)]);
        let elements_j = subspaces.map(|index| &elements[(j, index)]);

        mat_element(elements_j, elements_i)
    }
}

/// Returns, for each product state in `elements`, the mixed-radix index of its states in the
/// subspaces not listed in `action_indices`.
///
/// An operator acting only on `action_indices` couples two product states only if their keys are
/// equal. The key is bounded by the product of the subspace sizes, so it fits in `usize`.
pub(crate) fn spectator_keys<'e>(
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

/// Returns whether `indices` lists each of the subspaces `0..subspaces_len` exactly once.
fn covers_all_subspaces(indices: &[usize], subspaces_len: usize) -> bool {
    let mut covered = vec![false; subspaces_len];
    for &index in indices {
        match covered.get_mut(index) {
            Some(seen @ false) => *seen = true,
            _ => return false,
        }
    }

    indices.len() == subspaces_len
}

impl<M: MatrixLike> Operator<M> {
    pub fn from_mel<'a, E, const N: usize, F>(
        elements: &'a BasisElementsRef<'a>,
        action_subspaces: [Id; N],
        mat_element: F,
    ) -> Self
    where
        E: Zero,
        M: MatrixCreation<E>,
        F: FnMut([Braket<&'a SubspaceElement>; N]) -> E + 'a,
    {
        let mel = get_mel(elements, action_subspaces, mat_element);
        let mat = M::from_fn(elements.len(), elements.len(), mel);

        Self(mat)
    }

    pub fn from_diag_mel<'a, E, const N: usize, F>(
        elements: &'a BasisElementsRef<'a>,
        action_subspaces: [Id; N],
        mat_element: F,
    ) -> Self
    where
        E: Zero,
        M: MatrixCreation<E>,
        F: FnMut([&'a SubspaceElement; N]) -> E + 'a,
    {
        let mel = get_diagonal_mel(elements, action_subspaces, mat_element);
        let mat = M::from_fn(elements.len(), elements.len(), mel);

        Self(mat)
    }

    pub fn from_transform_mel<'a, E, const N: usize, const K: usize, F>(
        elements: &'a BasisElementsRef<'a>,
        subspaces: [Id; N],
        elements_transform: &'a BasisElementsRef<'a>,
        subspaces_transform: [Id; K],
        mat_element: F,
    ) -> Self
    where
        E: Zero,
        M: MatrixCreation<E>,
        F: FnMut([&'a SubspaceElement; N], [&'a SubspaceElement; K]) -> E + 'a,
    {
        let mel = get_transform_mel(elements, elements_transform, subspaces, subspaces_transform, mat_element);
        let mat = M::from_fn(elements_transform.len(), elements.len(), mel);

        Self(mat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast_braket;
    use crate::space::{
        BasisElements,
        BasisId,
        SpaceBasis,
        SubspaceBasisOf,
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct ElectronSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct NuclearSpin(u32, i32);
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Vibrational(i32);

    type Ids = (BasisId<ElectronSpin>, BasisId<NuclearSpin>, BasisId<Vibrational>);

    fn basis() -> (BasisElements, Ids) {
        let mut basis = SpaceBasis::default();

        let e_basis = SubspaceBasisOf::new(vec![ElectronSpin(1, -1), ElectronSpin(1, 1)]);
        let e_id = basis.push_subspace(e_basis);

        let nuclear = SubspaceBasisOf::new(vec![NuclearSpin(1, -1), NuclearSpin(1, 1)]);
        let n_id = basis.push_subspace(nuclear);

        let vib = SubspaceBasisOf::new(vec![Vibrational(-1), Vibrational(-2)]);
        let vib_id = basis.push_subspace(vib);

        (basis.get_basis(), (e_id, n_id, vib_id))
    }

    /// Encodes which electron and vibrational states a matrix element was given.
    fn encode(e: Braket<ElectronSpin>, vib: Braket<Vibrational>) -> f64 {
        (1000 * e.bra.1 + 100 * e.ket.1 + 10 * vib.bra.0 + vib.ket.0) as f64
    }

    #[test]
    fn test_get_mel() {
        let (basis, (e_id, n_id, vib_id)) = basis();
        let elements = basis.as_ref();

        let mut mel = get_mel(&elements, [e_id.0, vib_id.0], |[e, vib]| {
            encode(cast_braket!(e, ElectronSpin).map(|e| *e), vib.map(|v| vib_id.cast(v)))
        });

        for i in basis.indices_iter() {
            for j in basis.indices_iter() {
                // bra from row i, ket from column j; zero unless the nuclear spin agrees
                let expected = if basis[(i, n_id)] == basis[(j, n_id)] {
                    let e = Braket::new(basis[(i, e_id)], basis[(j, e_id)]);
                    let vib = Braket::new(basis[(i, vib_id)], basis[(j, vib_id)]);

                    encode(e, vib)
                } else {
                    0.0
                };

                assert_eq!(mel(i, j), expected, "i = {i}, j = {j}");
            }
        }
    }

    #[test]
    fn test_get_diagonal_mel() {
        let (basis, (e_id, _, vib_id)) = basis();
        let elements = basis.as_ref();

        let mut mel = get_diagonal_mel(&elements, [e_id.0, vib_id.0], |[e, vib]| {
            let e = e_id.cast(e);
            let vib = vib_id.cast(vib);

            encode(Braket::new(e, e), Braket::new(vib, vib))
        });

        for i in basis.indices_iter() {
            for j in basis.indices_iter() {
                let expected = if i == j {
                    let e = basis[(i, e_id)];
                    let vib = basis[(i, vib_id)];

                    encode(Braket::new(e, e), Braket::new(vib, vib))
                } else {
                    0.0
                };

                assert_eq!(mel(i, j), expected, "i = {i}, j = {j}");
            }
        }
    }

    #[test]
    fn test_get_transform_mel_identity() {
        let (basis, (e_id, n_id, vib_id)) = basis();
        let elements = basis.as_ref();

        // The subspace lists may be given in any order.
        let mut mel = get_transform_mel(
            &elements,
            &elements,
            [vib_id.0, e_id.0, n_id.0],
            [e_id.0, n_id.0, vib_id.0],
            |[vib, e, n], [e_t, n_t, vib_t]| {
                let original = (e_id.cast(e), n_id.cast(n), vib_id.cast(vib));
                let transformed = (e_id.cast(e_t), n_id.cast(n_t), vib_id.cast(vib_t));

                if original == transformed { 1.0 } else { 0.0 }
            },
        );

        for i in basis.indices_iter() {
            for j in basis.indices_iter() {
                assert_eq!(mel(i, j), if i == j { 1.0 } else { 0.0 }, "i = {i}, j = {j}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "Action subspace ID is larger than subspace size")]
    fn test_get_mel_invalid_action() {
        let (basis, _) = basis();
        let elements = basis.as_ref();

        let _ = get_mel(&elements, [Id(3)], |_| 1.0);
    }

    #[test]
    #[should_panic(expected = "Action subspace ID is larger than subspace size")]
    fn test_get_diagonal_mel_invalid_action() {
        let (basis, _) = basis();
        let elements = basis.as_ref();

        let _ = get_diagonal_mel(&elements, [Id(3)], |_| 1.0);
    }

    #[test]
    #[should_panic(expected = "Transformed subspaces do not cover whole transformed basis")]
    fn test_transform_missing_subspace() {
        let (basis, (e_id, n_id, vib_id)) = basis();
        let elements = basis.as_ref();

        let _ = get_transform_mel(&elements, &elements, [e_id.0, n_id.0, vib_id.0], [e_id.0, n_id.0], |_, _| 1.0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn test_get_mel_out_of_range() {
        let (basis, (e_id, _, _)) = basis();
        let elements = basis.as_ref();

        let mut mel = get_mel(&elements, [e_id.0], |_| 1.0);
        mel(basis.len(), 0);
    }

    #[test]
    #[should_panic(expected = "Subspaces do not cover whole basis")]
    fn test_transform_repeated_subspace() {
        let (basis, (e_id, n_id, vib_id)) = basis();
        let elements = basis.as_ref();

        let _ = get_transform_mel(
            &elements,
            &elements,
            [e_id.0, e_id.0, vib_id.0],
            [e_id.0, n_id.0, vib_id.0],
            |_, _| 1.0,
        );
    }

    #[test]
    #[cfg(feature = "faer")]
    #[rustfmt::skip]
    fn test_operator_faer() {
        use faer::{Mat, mat};
        use crate::{operator::{Operator, Braket}, operator_diag_mel, operator_mel};

        let (basis, (e_id, _, vib_id)) = basis();

        let operator = Operator::<Mat<f64>>::from_mel(
            &basis.as_ref(),
            [e_id.0, vib_id.0],
            |[e_braket, vib_braket]| {
                let e_braket = Braket {
                    bra: e_id.cast(e_braket.bra),
                    ket: e_id.cast(e_braket.ket),
                };
                
                let vib_braket = Braket {
                    bra: vib_id.cast(vib_braket.bra),
                    ket: vib_id.cast(vib_braket.ket),
                };

                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            },
        );
        let expected = mat![
            [0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0],
            [0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0],
            [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0],
            [1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0],
            [1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0],
            [0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1],
            [0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1],
        ];

        assert_eq!(expected, operator.0);

        let operator_short: Operator<Mat<f64>> = operator_mel!(basis.as_ref(),
            [e_id, vib_id],
            |[e_braket, vib_braket]| {
                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            }
        );
        assert_eq!(operator_short.0, operator.0);

        let operator_diag: Operator<Mat<f64>> = operator_diag_mel!(&basis.as_ref(),
            [e_id, vib_id],
            |[e, vib]| {
                10. * e.0 as f64 + e.1 as f64 + 0.1 * vib.0 as f64
            }
        );
        let expected = mat![
            [8.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 8.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 10.9, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 8.8, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 10.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.8, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.8],
        ];
        assert_eq!(expected, operator_diag.0);
    }

    #[test]
    #[cfg(feature = "nalgebra")]
    #[rustfmt::skip]
    fn test_operator_nalgebra() {
        use nalgebra::{DMatrix};
        use crate::{cast_braket, operator::Operator, operator_diag_mel, operator_mel};

        let (basis, (e_id, _, vib_id)) = basis();

        let operator = Operator::<DMatrix<f64>>::from_mel(
            &basis.as_ref(),
            [e_id.0, vib_id.0],
            |[e_braket, vib_braket]| {
                let e_braket = cast_braket!(e_braket, ElectronSpin);
                let vib_braket = cast_braket!(vib_braket, Vibrational);

                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            },
        );

        let expected = DMatrix::from_vec(8, 8,
            vec![
                0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0,
                0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0,
                0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0,
                0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0,
                1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0,
                1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0,
                0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1,
                0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1
            ]).transpose();

        assert_eq!(expected, operator.0);

        let operator_short: Operator<DMatrix<f64>> = operator_mel!(basis,
            [e_id, vib_id],
            |[e_braket, vib_braket]| {
                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            }
        );

        assert_eq!(operator_short.0, operator.0);

        let operator_diag: Operator<DMatrix<f64>> = operator_diag_mel!(basis,
            [e_id, vib_id],
            |[e, vib]| {
                10. * e.0 as f64 + e.1 as f64 + 0.1 * vib.0 as f64
            }
        );
        let expected = DMatrix::from_vec(8, 8, vec![
            8.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 10.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 8.9, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 10.9, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 8.8, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 10.8, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.8, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.8,
        ]);
        assert_eq!(expected, operator_diag.0);
    }

    #[test]
    #[cfg(feature = "ndarray")]
    #[rustfmt::skip]
    fn test_operator_ndarray() {
        use ndarray::{Array2};
        use crate::{cast_braket, operator::Operator, operator_diag_mel, operator_mel};

        let (basis, (e_id, _, vib_id)) = basis();

        let operator = Operator::<Array2<f64>>::from_mel(
            &basis.as_ref(),
            [e_id.0, vib_id.0],
            |[e_braket, vib_braket]| {
                let e_braket = cast_braket!(e_braket, ElectronSpin);
                let vib_braket = cast_braket!(vib_braket, Vibrational);

                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            },
        );

        let expected = Array2::from_shape_vec((8, 8),
            vec![
                0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0,
                0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0,
                0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1089.0, 1109.0,
                0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 1091.0, 1111.0,
                1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0,
                1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0,
                0.0, 0.0, 1089.0, 1109.0, 0.0, 0.0, 0.1, 0.1,
                0.0, 0.0, 1091.0, 1111.0, 0.0, 0.0, 0.1, 0.1
            ]
        ).unwrap();

        assert_eq!(expected, operator.0);

        let operator_short: Operator<Array2<f64>> = operator_mel!(basis,
            [e_id, vib_id],
            |[e_braket, vib_braket]| {
                if vib_braket.ket != vib_braket.bra {
                    ((e_braket.ket.0 * 1000 + e_braket.bra.0 * 100) as i32 + e_braket.ket.1 * 10 + e_braket.bra.1)
                        as f64
                } else {
                    0.1
                }
            }
        );

        assert_eq!(operator_short.0, operator.0);

        let operator_diag: Operator<Array2<f64>> = operator_diag_mel!(basis,
            [e_id, vib_id],
            |[e, vib]| {
                10. * e.0 as f64 + e.1 as f64 + 0.1 * vib.0 as f64
            }
        );
        let expected = Array2::from_shape_vec((8, 8), vec![
            8.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 10.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 8.9, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 10.9, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 8.8, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 10.8, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.8, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.8,
        ]).unwrap();
        assert_eq!(expected, operator_diag.0);
    }

    #[test]
    #[cfg(feature = "faer")]
    fn test_transform_faer() {
        use faer::{
            Mat,
            mat,
        };

        use crate::operator_transform_mel;

        #[derive(Clone, Copy, Debug, PartialEq)]
        struct CombinedSpin(u32, i32);

        let (basis, (e_id, n_id, vib_id)) = basis();

        let mut basis_transform = SpaceBasis::default();

        let s_basis = SubspaceBasisOf::new(vec![
            CombinedSpin(2, -2),
            CombinedSpin(2, 0),
            CombinedSpin(2, 2),
            CombinedSpin(0, 0),
        ]);
        let s_transf_id = basis_transform.push_subspace(s_basis);

        let vib = SubspaceBasisOf::new(vec![Vibrational(-1), Vibrational(-2)]);
        let vib_transf_id = basis_transform.push_subspace(vib);
        let basis_transform = basis_transform.get_basis();

        let transform: Operator<Mat<f64>> = operator_transform_mel!(
            basis,
            [e_id, n_id, vib_id],
            basis_transform,
            [s_transf_id, vib_transf_id],
            |[e, n, _vib], [s, _vib_t]| {
                if e.1 + n.1 != s.1 {
                    return 0.;
                }
                let factor = if _vib.0 * _vib_t.0 == 2 { -1. } else { 1. };

                factor * (s.0 as f64 + 0.1 * s.1 as f64 + e.0 as f64)
            }
        );

        let expected = mat![
            [2.8, 0.0, 0.0, 0.0, -2.8, 0.0, 0.0, 0.0],
            [0.0, 3.0, 3.0, 0.0, 0.0, -3.0, -3.0, 0.0],
            [0.0, 0.0, 0.0, 3.2, 0.0, 0.0, 0.0, -3.2],
            [0.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0],
            [-2.8, 0.0, 0.0, 0.0, 2.8, 0.0, 0.0, 0.0],
            [0.0, -3.0, -3.0, 0.0, 0.0, 3.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, -3.2, 0.0, 0.0, 0.0, 3.2],
            [0.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        ];
        assert_eq!(expected, transform.0);
    }
}
