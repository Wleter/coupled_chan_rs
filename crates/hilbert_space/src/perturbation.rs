//! Effective operators on a subspace from couplings to excluded states.
//!
//! A space is split into the states `P` kept in a calculation and the excluded states `Q`.
//! [`van_vleck`] gives the second-order correction that the couplings between `P` and `Q` add to
//! the Hamiltonian in `P`; [`van_vleck_in_eigenbases`] gives the same when `P` and `Q` are
//! already given in eigenbases of their Hamiltonians.

use cc_matrix_utils::faer::diagonalize;
use faer::{
    Mat,
    MatRef,
};

/// Relative tolerance for an energy gap between `P` and `Q`, measured against the largest
/// absolute energy of both; smaller gaps make [`van_vleck`] panic.
pub const DEGENERACY_TOLERANCE: f64 = 1e-10;

/// Returns the second-order (Van Vleck) correction to the Hamiltonian in `P` from the coupling
/// `v_pq` to the excluded states `Q`.
///
/// `h_p` and `h_q` are the (real symmetric) unperturbed Hamiltonians in `P` and `Q`, `v_pq` the
/// coupling with rows in `P` and columns in `Q`, all in the same energy unit. With `ε` and `|i⟩`
/// the eigenvalues and eigenvectors of `h_p` and `h_q`, the correction is
///
/// ```text
/// M_ij = ½ Σ_k V_ik V_kj [1 / (ε_i − ε_k) + 1 / (ε_j − ε_k)],   i, j ∈ P,  k ∈ Q,
/// ```
///
/// returned in the basis of `h_p` (rows and columns as in `h_p`), so the effective Hamiltonian is
/// `h_p + M`. It is symmetric, and does not depend on the choice of eigenvectors within degenerate
/// eigenvalues of `h_p` or `h_q`. It is zero if `Q` has no states.
///
/// For a coupling `λ v_pq` the correction scales as `λ²`, so for e.g. an `r⁻³` coupling it is the
/// coefficient of an `r⁻⁶` term.
///
/// Both Hamiltonians are diagonalised densely, `O(|P|³ + |Q|³)`; if they are known to be
/// diagonal, [`van_vleck_in_eigenbases`] skips this and needs only their energies.
///
/// # Panics
///
/// Panics if `h_p` or `h_q` is not square, `v_pq` is not `|P| × |Q|`, or an eigenvalue of `h_p`
/// and one of `h_q` differ by at most [`DEGENERACY_TOLERANCE`] times the largest absolute
/// eigenvalue: then `P` and `Q` are not separated in energy and the perturbation series does not
/// apply.
pub fn van_vleck(h_p: MatRef<f64>, h_q: MatRef<f64>, v_pq: MatRef<f64>) -> Mat<f64> {
    assert!(h_p.nrows() == h_p.ncols(), "h_p is not square");
    assert!(h_q.nrows() == h_q.ncols(), "h_q is not square");
    assert!(
        (v_pq.nrows(), v_pq.ncols()) == (h_p.nrows(), h_q.nrows()),
        "v_pq is not |P| × |Q|"
    );
    // without states in `P` or `Q` there is no coupling (and no eigendecomposition of an empty
    // matrix, which `faer` does not support)
    if h_p.nrows() == 0 || h_q.nrows() == 0 {
        return Mat::zeros(h_p.nrows(), h_p.nrows());
    }

    let (energies_p, u_p) = diagonalize(h_p);
    let (energies_q, u_q) = diagonalize(h_q);
    let v = u_p.transpose() * v_pq * &u_q;
    let correction = van_vleck_in_eigenbases(&energies_p, &energies_q, v.as_ref());

    &u_p * correction * u_p.transpose()
}

/// Returns the second-order (Van Vleck) correction of [`van_vleck`] for `P` and `Q` given in
/// eigenbases of their Hamiltonians, with the energies `energies_p` and `energies_q`.
///
/// `v_pq` is the coupling in these eigenbases, rows in `P` and columns in `Q`, and the correction
/// `M` is returned in the eigenbasis of `P`. Nothing is diagonalised, so the cost is that of the
/// sum, `O(|P|² |Q|)`. It is zero if `Q` has no states.
///
/// # Panics
///
/// Panics if `v_pq` is not `|P| × |Q|`, or an energy of `P` and one of `Q` differ by at most
/// [`DEGENERACY_TOLERANCE`] times the largest absolute energy.
pub fn van_vleck_in_eigenbases(energies_p: &[f64], energies_q: &[f64], v_pq: MatRef<f64>) -> Mat<f64> {
    assert!(
        (v_pq.nrows(), v_pq.ncols()) == (energies_p.len(), energies_q.len()),
        "v_pq is not |P| × |Q|"
    );

    let scale = (energies_p.iter().chain(energies_q)).fold(0.0, |max: f64, e| max.max(e.abs()));
    // a_ik = V_ik / (ε_i − ε_k), so M = ½ (A Vᵀ + V Aᵀ) = ½ (A Vᵀ + (A Vᵀ)ᵀ)
    let a = Mat::from_fn(v_pq.nrows(), v_pq.ncols(), |i, k| {
        let gap = energies_p[i] - energies_q[k];
        assert!(
            gap.abs() > DEGENERACY_TOLERANCE * scale,
            "degenerate P and Q energies {} and {}",
            energies_p[i],
            energies_q[k]
        );

        v_pq[(i, k)] / gap
    });
    let a_vt = &a * v_pq.transpose();

    Mat::from_fn(a_vt.nrows(), a_vt.ncols(), |i, j| 0.5 * (a_vt[(i, j)] + a_vt[(j, i)]))
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;

    /// Hamiltonian in `P` (2 states, one pair of degenerate states coupled weakly by `0.1`) and
    /// `Q` (3 states, above and below `P`), with a generic coupling.
    fn hamiltonians() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let h_p = Mat::from_fn(2, 2, |i, j| [[1.0, 0.1], [0.1, 1.0]][i][j]);
        let h_q = Mat::from_fn(3, 3, |i, j| [[3.0, 0.4, 0.0], [0.4, 4.0, 0.2], [0.0, 0.2, -2.0]][i][j]);
        let v_pq = Mat::from_fn(2, 3, |i, k| [[0.3, -0.7, 0.5], [0.2, 0.6, -0.4]][i][k]);

        (h_p, h_q, v_pq)
    }

    /// Eigenvalues of the whole Hamiltonian with coupling `λ v_pq`, ascending.
    fn exact_energies(h_p: &Mat<f64>, h_q: &Mat<f64>, v_pq: &Mat<f64>, lambda: f64) -> Vec<f64> {
        let (p, q) = (h_p.nrows(), h_q.nrows());
        let full = Mat::from_fn(p + q, p + q, |i, j| match (i < p, j < p) {
            (true, true) => h_p[(i, j)],
            (false, false) => h_q[(i - p, j - p)],
            (true, false) => lambda * v_pq[(i, j - p)],
            (false, true) => lambda * v_pq[(j, i - p)],
        });

        diagonalize(full.as_ref()).0
    }

    #[test]
    fn test_van_vleck_against_exact() {
        // with no coupling inside P or Q the third order vanishes, so the eigenvalues of
        // h_p + λ² M approach the exact P energies (the two between -2 and 3) as λ⁴
        let (h_p, h_q, v_pq) = hamiltonians();
        let correction = van_vleck(h_p.as_ref(), h_q.as_ref(), v_pq.as_ref());

        let error = |lambda: f64| {
            let effective = &h_p + &correction * faer::Scale(lambda * lambda);
            let approximate = diagonalize(effective.as_ref()).0;
            let exact = exact_energies(&h_p, &h_q, &v_pq, lambda);

            (approximate[0] - exact[1]).abs().max((approximate[1] - exact[2]).abs())
        };

        let (coarse, fine) = (error(0.1), error(0.05));
        assert!(coarse < 1e-5, "error {coarse:e} at λ = 0.1");
        assert_approx_eq!((coarse / fine).log2(), 4.0, 0.05, "order of the error");
    }

    #[test]
    fn test_van_vleck_in_eigenbases_against_exact() {
        // diagonal Hamiltonians: the eigenvalues of diag(ε_P) + λ² M approach the exact P energies
        // (the two between -2 and 3) as λ⁴
        let (energies_p, energies_q) = ([1.0, 1.1], [3.0, 4.0, -2.0]);
        let diagonal = |e: &[f64]| Mat::from_fn(e.len(), e.len(), |i, j| if i == j { e[i] } else { 0.0 });
        let (h_p, h_q) = (diagonal(&energies_p), diagonal(&energies_q));
        let (_, _, v_pq) = hamiltonians();
        let correction = van_vleck_in_eigenbases(&energies_p, &energies_q, v_pq.as_ref());

        let error = |lambda: f64| {
            let effective = &h_p + &correction * faer::Scale(lambda * lambda);
            let approximate = diagonalize(effective.as_ref()).0;
            let exact = exact_energies(&h_p, &h_q, &v_pq, lambda);

            (approximate[0] - exact[1]).abs().max((approximate[1] - exact[2]).abs())
        };

        let (coarse, fine) = (error(0.1), error(0.05));
        assert!(coarse < 1e-5, "error {coarse:e} at λ = 0.1");
        assert_approx_eq!((coarse / fine).log2(), 4.0, 0.05, "order of the error");
    }

    #[test]
    fn test_van_vleck_in_eigenbases_empty_q() {
        let correction = van_vleck_in_eigenbases(&[1.0, 1.1], &[], Mat::<f64>::zeros(2, 0).as_ref());

        assert_eq!(correction, Mat::<f64>::zeros(2, 2));
    }

    #[test]
    fn test_van_vleck_basis_change() {
        // rotating P and Q rotates the correction with P: Rᵀ M R
        let (h_p, h_q, v_pq) = hamiltonians();
        let angle = |t: f64, n: usize| {
            Mat::from_fn(n, n, |i, j| match (i, j) {
                (0, 0) | (1, 1) => t.cos(),
                (0, 1) => -t.sin(),
                (1, 0) => t.sin(),
                _ => (i == j) as u8 as f64,
            })
        };
        let (r, s) = (angle(0.3, 2), angle(-1.1, 3));

        let correction = van_vleck(h_p.as_ref(), h_q.as_ref(), v_pq.as_ref());
        let rotated = van_vleck(
            (r.transpose() * &h_p * &r).as_ref(),
            (s.transpose() * &h_q * &s).as_ref(),
            (r.transpose() * &v_pq * &s).as_ref(),
        );

        assert_approx_eq!(mat => rotated, r.transpose() * correction * &r, 1e-13);
    }

    #[test]
    #[should_panic(expected = "degenerate P and Q energies")]
    fn test_van_vleck_degenerate() {
        let (h_p, _, v_pq) = hamiltonians();
        let h_q = Mat::from_fn(3, 3, |i, j| if i == j { [3.0, 0.9, 2.0][i] } else { 0.0 });

        van_vleck(h_p.as_ref(), h_q.as_ref(), v_pq.as_ref());
    }

    #[test]
    fn test_van_vleck_empty_q() {
        let (h_p, _, _) = hamiltonians();
        let correction = van_vleck(
            h_p.as_ref(),
            Mat::<f64>::zeros(0, 0).as_ref(),
            Mat::<f64>::zeros(2, 0).as_ref(),
        );

        assert_eq!(correction, Mat::<f64>::zeros(2, 2));
    }

    #[test]
    #[should_panic(expected = "v_pq is not |P| × |Q|")]
    fn test_van_vleck_coupling_shape() {
        let (h_p, h_q, _) = hamiltonians();

        van_vleck(h_p.as_ref(), h_q.as_ref(), Mat::<f64>::zeros(3, 2).as_ref());
    }
}
