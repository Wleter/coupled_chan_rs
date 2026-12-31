use faer::diag::{
    DiagMut,
    DiagRef,
};
use faer::dyn_stack::{
    MemBuffer,
    MemStack,
    StackReq,
};
use faer::linalg::evd::self_adjoint_evd;
use faer::linalg::{
    self,
    cholesky,
    lu,
    temp_mat_scratch,
    temp_mat_uninit,
    temp_mat_zeroed,
};
use faer::perm::PermRef;
use faer::utils::bound::IdxInc;
use faer::{
    Mat,
    MatMut,
    MatRef,
    Par,
    Shape,
    make_guard,
    mat,
    unzip,
    zip,
};

use crate::{
    MatrixCreation,
    MatrixLike,
};
impl<E> MatrixLike for Mat<E> {}

impl<E> MatrixCreation<E> for Mat<E> {
    fn from_fn(nrows: usize, ncols: usize, f: impl FnMut(usize, usize) -> E) -> Self {
        Mat::from_fn(nrows, ncols, f)
    }
}

pub fn diagonalize(mat: MatRef<f64>) -> (Vec<f64>, Mat<f64>) {
    // `self_adjoint_eigen` panics on an empty matrix
    if mat.nrows() == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }

    let eigen = mat
        .self_adjoint_eigen(faer::Side::Upper)
        .unwrap_or_else(|e| panic!("symmetric eigendecomposition failed with error {e:?} for matrix {mat:?}"));
    let values = eigen.S().column_vector().iter().copied().collect();

    (values, eigen.U().to_owned())
}

pub fn get_ldlt_inverse_buffer(size: usize) -> MemBuffer {
    MemBuffer::new(
        temp_mat_scratch::<f64>(size, 1).and(temp_mat_scratch::<f64>(size, size)).and(
            cholesky::ldlt::factor::cholesky_in_place_scratch::<f64>(size, faer::Par::Seq, Default::default())
                .or(cholesky::ldlt::inverse::inverse_scratch::<f64>(size, faer::Par::Seq)),
        ),
    )
}

pub fn get_lblt_inverse_buffer(size: usize) -> MemBuffer {
    MemBuffer::new(
        temp_mat_scratch::<f64>(size, size)
            .and(temp_mat_scratch::<f64>(size, 1))
            .and(temp_mat_scratch::<f64>(size, 1))
            .and(StackReq::new::<usize>(2 * size))
            .and(
                cholesky::lblt::factor::cholesky_in_place_scratch::<usize, f64>(size, faer::Par::Seq, Default::default())
                    .or(cholesky::lblt::inverse::inverse_scratch::<usize, f64>(size, faer::Par::Seq)),
            ),
    )
}

pub fn get_lu_inverse_buffer(size: usize) -> MemBuffer {
    MemBuffer::new(
        temp_mat_scratch::<f64>(size, size)
            .and(temp_mat_scratch::<f64>(size, size))
            .and(StackReq::new::<usize>(2 * size))
            .and(
                lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(
                    size,
                    size,
                    faer::Par::Seq,
                    Default::default(),
                )
                .or(lu::partial_pivoting::inverse::inverse_scratch::<usize, f64>(
                    size,
                    faer::Par::Seq,
                )),
            ),
    )
}

pub fn get_self_adjoint_evd_buffer(size: usize) -> MemBuffer {
    MemBuffer::new(linalg::evd::self_adjoint_evd_scratch::<f64>(
        size,
        linalg::evd::ComputeEigenvectors::Yes,
        Par::Seq,
        Default::default(),
    ))
}

pub fn inverse_lu_inplace(mat: MatRef<f64>, mut out: MatMut<f64>, buffer: &mut MemBuffer) {
    assert!(mat.nrows() == mat.ncols());
    let dim: usize = mat.nrows();
    zip!(out.as_mut(), mat).for_each(|unzip!(o, m)| *o = *m);

    let stack = MemStack::new(buffer);

    let (mut l, stack) = unsafe { temp_mat_uninit::<f64, _, _>(dim, dim, stack) };
    let mut l = mat::AsMatMut::as_mat_mut(&mut l);

    let (mut u, stack) = temp_mat_zeroed::<f64, _, _>(dim, dim, stack);
    let mut u = mat::AsMatMut::as_mat_mut(&mut u);

    let (mut perm, stack) = stack.make_with(dim, |_| 0usize);
    let (mut perm_inv, stack) = stack.make_with(dim, |_| 0usize);

    lu::partial_pivoting::factor::lu_in_place(
        out.as_mut(),
        &mut perm,
        &mut perm_inv,
        faer::Par::Seq,
        stack,
        Default::default(),
    );

    u.copy_from_triangular_upper(&out);

    zip!(&mut l, &out).for_each_triangular_lower(linalg::zip::Diag::Skip, |unzip!(l, o)| *l = *o);
    zip!(&mut l).for_each_triangular_upper(linalg::zip::Diag::Skip, |unzip!(x)| *x = 0.);
    l.as_mut().diagonal_mut().fill(1.);

    let perm_ref = unsafe { PermRef::new_unchecked(&perm, &perm_inv, dim) };

    lu::partial_pivoting::inverse::inverse(out.as_mut(), l.as_ref(), u.as_ref(), perm_ref, faer::Par::Seq, stack);
}

/// Should be faster for symmetric matrices but did not observed that.
pub fn inverse_lblt_inplace(mat: MatRef<f64>, out: MatMut<f64>, buffer: &mut MemBuffer) {
    inverse_lblt_inplace_nodes(mat, out, buffer);
}

pub fn inverse_lblt_inplace_nodes(mat: MatRef<f64>, mut out: MatMut<f64>, buffer: &mut MemBuffer) -> u64 {
    let dim: usize = mat.nrows();
    let stack = MemStack::new(buffer);

    let (mut diag, stack) = unsafe { temp_mat_uninit::<f64, _, _>(dim, 1, stack) };
    let mut diag = mat::AsMatMut::as_mat_mut(&mut diag).col_mut(0).as_diagonal_mut();

    // zeroed: the factorisation skips writing `sub_diag[k]` when column `k` needs no
    // elimination, and both the inverse and the negative count read every entry
    let (mut sub_diag, stack) = temp_mat_zeroed::<f64, _, _>(dim, 1, stack);
    let mut sub_diag = mat::AsMatMut::as_mat_mut(&mut sub_diag).col_mut(0).as_diagonal_mut();

    let (mut l, stack) = unsafe { temp_mat_uninit::<f64, _, _>(dim, dim, stack) };
    let mut l = mat::AsMatMut::as_mat_mut(&mut l);

    let (mut perm, stack) = stack.make_with(dim, |_| 0usize);
    let (mut perm_inv, stack) = stack.make_with(dim, |_| 0usize);

    zip!(&mut l, &mat).for_each(|unzip!(l, m)| *l = *m);

    cholesky::lblt::factor::cholesky_in_place(
        l.as_mut(),
        sub_diag.as_mut(),
        &mut perm,
        &mut perm_inv,
        faer::Par::Seq,
        stack,
        Default::default(),
    );

    diag.copy_from(l.as_ref().diagonal());
    l.as_mut().diagonal_mut().fill(1.);
    zip!(&mut l).for_each_triangular_upper(linalg::zip::Diag::Skip, |unzip!(x)| *x = 0.);

    let negative = lblt_negative_count(diag.as_ref(), sub_diag.as_ref());

    let perm_ref = unsafe { PermRef::new_unchecked(&perm, &perm_inv, dim) };

    cholesky::lblt::inverse::inverse(
        out.as_mut(),
        l.as_ref(),
        diag.as_ref(),
        sub_diag.as_ref(),
        perm_ref,
        Par::Seq,
        stack,
    );
    copy_lower_to_upper(out.as_mut());

    negative
}

/// Returns the number of negative eigenvalues of the block diagonal factor `B` of an LBLᵀ
/// factorisation.
///
/// faer stores a 1×1 block at `k` as `diag[k]` with `subdiag[k] = 0`, and a 2×2 block
/// `[[a, b], [b, c]]` at `k, k + 1` as `diag[k] = a`, `diag[k + 1] = c`, `subdiag[k] = b`,
/// `subdiag[k + 1] = 0`. The eigenvalues of a 2×2 block have product `a c - b^2` and sum `a + c`:
/// a negative product means one negative eigenvalue, a positive one means two if the sum is
/// negative and none otherwise, and a zero product leaves one eigenvalue of sign `a + c`.
fn lblt_negative_count(diag: DiagRef<f64>, sub_diag: DiagRef<f64>) -> u64 {
    let diag = diag.column_vector();
    let sub_diag = sub_diag.column_vector();

    let mut negative = 0;
    let mut k = 0;
    while k < diag.nrows() {
        if sub_diag[k] == 0. {
            if diag[k] < 0. {
                negative += 1;
            }
            k += 1;
        } else {
            let (a, b, c) = (diag[k], sub_diag[k], diag[k + 1]);
            let det = a * c - b * b;
            if det < 0. {
                negative += 1;
            } else if a + c < 0. {
                negative += if det > 0. { 2 } else { 1 };
            }
            k += 2;
        }
    }

    negative
}

pub fn inverse_ldlt_inplace(mat: MatRef<f64>, out: MatMut<f64>, buffer: &mut MemBuffer) {
    inverse_ldlt_inplace_nodes(mat, out, buffer);
}

pub fn inverse_ldlt_inplace_nodes(mat: MatRef<f64>, mut out: MatMut<f64>, buffer: &mut MemBuffer) -> u64 {
    let dim: usize = mat.nrows();

    let stack = MemStack::new(buffer);

    let (mut diag, stack) = unsafe { temp_mat_uninit::<f64, _, _>(dim, 1, stack) };
    let mut diag = mat::AsMatMut::as_mat_mut(&mut diag).col_mut(0).as_diagonal_mut();

    let (mut l, stack) = unsafe { temp_mat_uninit::<f64, _, _>(dim, dim, stack) };
    let mut l = mat::AsMatMut::as_mat_mut(&mut l);

    zip!(&mut l, &mat).for_each(|unzip!(l, m)| *l = *m);

    cholesky::ldlt::factor::cholesky_in_place(l.as_mut(), Default::default(), faer::Par::Seq, stack, Default::default())
        .unwrap_or_else(|e| panic!("LDLT decomposition failed with error {e} for matrix {mat:?}"));

    diag.copy_from(l.as_ref().diagonal());
    l.as_mut().diagonal_mut().fill(1.);
    zip!(&mut l).for_each_triangular_upper(linalg::zip::Diag::Skip, |unzip!(x)| *x = 0.);

    let negative = diag.as_ref().column_vector().iter().filter(|&&d| d < 0.).count() as u64;

    cholesky::ldlt::inverse::inverse(out.as_mut(), l.as_ref(), diag.as_ref(), Par::Seq, stack);
    copy_lower_to_upper(out.as_mut());

    negative
}

/// Copies the lower triangle of the square matrix `mat` to its upper triangle.
///
/// Indices are branded with the matrix dimension, so indexing needs no bounds checks.
pub fn copy_lower_to_upper(mat: MatMut<f64>) {
    let (rows, cols) = mat.shape();
    assert_eq!(rows, cols, "copy_lower_to_upper requires a square matrix");

    make_guard!(n);
    let n = rows.bind(n);
    let mut mat = mat.as_shape_mut(n, n);

    for j in n.indices() {
        for i in IdxInc::ZERO.to(j.to_incl()) {
            mat[(i, j)] = mat[(j, i)];
        }
    }
}

pub fn self_adjoint_evd_inplace(mat: MatRef<f64>, s: DiagMut<f64>, u: Option<MatMut<f64>>, buffer: &mut MemBuffer) {
    let stack = MemStack::new(buffer);

    self_adjoint_evd(mat, s, u, Par::Seq, stack, Default::default())
        .unwrap_or_else(|e| panic!("symmetric eigendecomposition failed with error {e:?} for matrix {mat:?}"));
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use faer::Col;

    use super::*;

    /// Returns `Q diag(eigenvalues) Qᵀ` with the dense Householder reflection
    /// `Q = I - 2 v vᵀ / (vᵀ v)`, `v = (1, 2, ..., n)`, so the eigenvalues are known exactly.
    fn symmetric_with_eigenvalues(eigenvalues: &[f64]) -> Mat<f64> {
        let n = eigenvalues.len();
        let v: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let norm2: f64 = v.iter().map(|x| x * x).sum();

        let q = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 } - 2.0 * v[i] * v[j] / norm2);
        let d = Mat::from_fn(n, n, |i, j| if i == j { eigenvalues[i] } else { 0.0 });

        &q * &d * q.transpose()
    }

    /// Returns the block diagonal matrix with the given square blocks.
    fn block_diagonal(blocks: &[Mat<f64>]) -> Mat<f64> {
        let n = blocks.iter().map(|b| b.nrows()).sum();
        let mut mat = Mat::zeros(n, n);
        let mut start = 0;
        for block in blocks {
            let size = block.nrows();
            mat.submatrix_mut(start, start, size, size).copy_from(block);
            start += size;
        }

        mat
    }

    fn assert_is_inverse(mat: &Mat<f64>, inverse: &Mat<f64>) {
        let identity = Mat::<f64>::identity(mat.nrows(), mat.ncols());
        assert_approx_eq!(mat => mat * inverse, identity, 1e-12);
    }

    fn assert_symmetric(mat: &Mat<f64>) {
        assert_eq!(*mat, mat.transpose().to_owned());
    }

    /// Symmetric indefinite matrices whose LDLT factorisation needs no pivoting, with their number
    /// of negative eigenvalues.
    fn ldlt_cases() -> Vec<(Mat<f64>, u64)> {
        vec![
            (symmetric_with_eigenvalues(&[-3.0, -0.5, 1.0, 2.0, 4.0]), 2),
            (symmetric_with_eigenvalues(&[0.5, 1.0, 2.0, 4.0]), 0),
            (symmetric_with_eigenvalues(&[-0.5, -1.0, -2.0, -4.0]), 4),
            (Mat::from_fn(1, 1, |_, _| -2.0), 1),
        ]
    }

    #[test]
    fn test_inverse_ldlt() {
        for (i, (mat, negative)) in ldlt_cases().into_iter().enumerate() {
            let n = mat.nrows();
            let mut buffer = get_ldlt_inverse_buffer(n);

            let mut out = Mat::zeros(n, n);
            let nodes = inverse_ldlt_inplace_nodes(mat.as_ref(), out.as_mut(), &mut buffer);
            assert_eq!(nodes, negative, "case {i}");
            assert_is_inverse(&mat, &out);
            assert_symmetric(&out);

            let mut out_plain = Mat::zeros(n, n);
            inverse_ldlt_inplace(mat.as_ref(), out_plain.as_mut(), &mut buffer);
            assert_eq!(out_plain, out, "case {i}");
        }
    }

    #[test]
    fn test_inverse_lblt() {
        let swap = |b: f64| Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { b });
        let scalar = |d: f64| Mat::from_fn(1, 1, |_, _| d);

        // zero diagonals force 2x2 pivots; [[0, b], [b, 0]] has eigenvalues ±b
        let mut cases = vec![
            (block_diagonal(&[swap(1.0), scalar(3.0), scalar(4.0)]), 1),
            (block_diagonal(&[swap(1.0), swap(-2.0), scalar(-5.0)]), 3),
            (block_diagonal(&[scalar(2.0), swap(0.5), scalar(-1.0), swap(3.0)]), 3),
        ];
        cases.extend(ldlt_cases());

        for (i, (mat, negative)) in cases.into_iter().enumerate() {
            let n = mat.nrows();
            let mut buffer = get_lblt_inverse_buffer(n);

            let mut out = Mat::zeros(n, n);
            let nodes = inverse_lblt_inplace_nodes(mat.as_ref(), out.as_mut(), &mut buffer);
            assert_eq!(nodes, negative, "case {i}");
            assert_is_inverse(&mat, &out);
            assert_symmetric(&out);

            let mut out_plain = Mat::zeros(n, n);
            inverse_lblt_inplace(mat.as_ref(), out_plain.as_mut(), &mut buffer);
            assert_eq!(out_plain, out, "case {i}");
        }
    }

    #[test]
    fn test_lblt_negative_count() {
        // (diag, sub_diag, expected); 2x2 blocks [[a, b], [b, c]] start where sub_diag != 0
        let cases: [(&[f64], &[f64], u64); 6] = [
            (&[1.0, -2.0, 3.0], &[0.0, 0.0, 0.0], 1),
            // det = 0 - 1 < 0: eigenvalues ±1
            (&[0.0, 0.0], &[1.0, 0.0], 1),
            // det = 6 - 1 > 0, trace < 0: both negative, then a positive 1x1 block
            (&[-2.0, -3.0, 1.0], &[1.0, 0.0, 0.0], 2),
            // det = 6 - 1 > 0, trace > 0: both positive
            (&[2.0, 3.0], &[1.0, 0.0], 0),
            // det = 0: eigenvalues 0 and a + c
            (&[1.0, 1.0], &[1.0, 0.0], 0),
            (&[-1.0, -1.0, -4.0], &[1.0, 0.0, 0.0], 2),
        ];

        for (i, (diag, sub_diag, expected)) in cases.into_iter().enumerate() {
            let diag = Col::from_fn(diag.len(), |k| diag[k]);
            let sub_diag = Col::from_fn(sub_diag.len(), |k| sub_diag[k]);
            let negative = lblt_negative_count(diag.as_ref().as_diagonal(), sub_diag.as_ref().as_diagonal());
            assert_eq!(negative, expected, "case {i}");
        }
    }

    #[test]
    fn test_inverse_lu() {
        // non-symmetric, zero first pivot so partial pivoting is required
        let mat = Mat::from_fn(3, 3, |i, j| [[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 4.0]][i][j]);
        let mut buffer = get_lu_inverse_buffer(3);

        let mut out = Mat::zeros(3, 3);
        inverse_lu_inplace(mat.as_ref(), out.as_mut(), &mut buffer);
        assert_is_inverse(&mat, &out);
    }

    #[test]
    fn test_symmetric_evd() {
        let eigenvalues = [4.0, -3.0, 1.0, -0.5, 2.0];
        let mut sorted = eigenvalues;
        sorted.sort_by(f64::total_cmp);

        let mat = symmetric_with_eigenvalues(&eigenvalues);
        let n = mat.nrows();
        let expected_diag = Mat::from_fn(n, n, |i, j| if i == j { sorted[i] } else { 0.0 });

        // in-place EVD: eigenvalues ascending, Uᵀ A U diagonal
        let mut buffer = get_self_adjoint_evd_buffer(n);
        let mut s = Col::<f64>::zeros(n);
        let mut u = Mat::<f64>::zeros(n, n);
        self_adjoint_evd_inplace(mat.as_ref(), s.as_mut().as_diagonal_mut(), Some(u.as_mut()), &mut buffer);
        assert_approx_eq!(iter => s.iter().copied().collect::<Vec<_>>(), sorted, 1e-13);
        assert_approx_eq!(mat => u.transpose() * &mat * &u, expected_diag, 1e-13);

        // allocating version
        let (values, vectors) = diagonalize(mat.as_ref());
        assert_approx_eq!(iter => values, sorted, 1e-13);
        assert_approx_eq!(mat => vectors.transpose() * &mat * &vectors, expected_diag, 1e-13);
    }

    #[test]
    fn test_diagonalize_empty() {
        let (values, vectors) = diagonalize(Mat::zeros(0, 0).as_ref());

        assert!(values.is_empty());
        assert_eq!((vectors.nrows(), vectors.ncols()), (0, 0));
    }
}
