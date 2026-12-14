<!-- synced: f9c761a -->
# cc_matrix_utils

Foundation crate for dense linear algebra. Holds two minimal backend traits (`MatrixLike`,
`MatrixCreation`) with faer/nalgebra/ndarray impls, and a set of faer-only routines for
allocation-free symmetric inversion (LDLᵀ, Bunch–Kaufman LBLᵀ, LU) and symmetric
eigendecomposition. The routines read their scratch space from a preallocated faer `MemBuffer`.
In practice the crate is a faer helper library: the multi-channel propagators call the in-place
routines at every step. The nalgebra/ndarray parts provide matrix construction only.

**Depends on (internal):** none · **Used by:** `hilbert_space` (`MatrixLike`, `MatrixCreation`
for `Operator<M>`), `cc_propagator[multi_channel]` (buffers, `inverse_ldlt_inplace[_nodes]`,
`self_adjoint_evd_inplace` in Numerov, diabatic/quasi-adiabatic log-derivative and Airy
propagators), `coupled_chan` (`diagonalize` in `coupling.rs`).

**Features:** `faer`, `nalgebra`, `ndarray` (optional deps, all off by default); each one gates
the module with the same name. `cc_propagator` and `coupled_chan` enable `faer`. `nalgebra` and
`ndarray` can only be enabled through `hilbert_space`'s features of the same name, and no crate in
the workspace enables those, so these modules are only compiled with
`cargo check -p cc_matrix_utils --all-features`. That build passes. Tests (dev-dep
`cc_math_utils`) cover the faer routines only: inverses checked as `A · A⁻¹ ≈ I`, node counts and
EVDs against matrices `Q diag(λ) Qᵀ` with known eigenvalues.

## Files

### `src/lib.rs`
Feature-gated module declarations and the backend traits.
- `MatrixLike` (trait) — empty marker trait for a matrix type; the bound on
  `hilbert_space::Operator<M>`.
- `MatrixCreation<E>` (trait, `: MatrixLike`) — `from_fn(nrows, ncols, f)` builds a matrix from
  an element function; the only backend-generic operation.

### `src/faer.rs` (feature `faer`)
Trait impls for `Mat<E>`, plus `f64`-only allocation-free factorisation/inversion/EVD routines
built on faer's low-level API (`linalg::cholesky`, `linalg::lu`, `linalg::evd`, `dyn_stack`).
- `impl MatrixLike, MatrixCreation<E> for Mat<E>`.
- `diagonalize(mat)` (fn) — allocating symmetric EVD (reads the upper triangle) returning
  `(Vec<f64>, Mat<f64>)`, i.e. eigenvalues in ascending order and eigenvectors. Panics on failure.
- `get_ldlt_inverse_buffer(size)` / `get_lblt_inverse_buffer(size)` / `get_lu_inverse_buffer(size)`
  (fns) — allocate a `MemBuffer` big enough for the matching `inverse_*_inplace` call at
  dimension `size`.
- `get_self_adjoint_evd_buffer(size)` (fn) — `MemBuffer` for `self_adjoint_evd_inplace` with
  eigenvectors.
- `inverse_ldlt_inplace_nodes(mat, out, buffer) -> u64` (fn) — `out = mat⁻¹` for symmetric `mat`
  through unpivoted LDLᵀ, returning the number of negative entries of `D`. By Sylvester's law of
  inertia this is the number of negative eigenvalues of `mat`, which the propagators use for node
  counting. Panics if the factorisation fails.
- `inverse_ldlt_inplace(mat, out, buffer)` (fn) — same, discarding the count. This is the variant
  the propagators use.
- `inverse_lblt_inplace_nodes(..) -> u64` (fn) — symmetric inverse through Bunch–Kaufman LBLᵀ
  (pivoted, 1×1/2×2 blocks) plus the negative-eigenvalue count of the block diagonal
  (`lblt_negative_count`). Unused.
- `inverse_lblt_inplace(..)` (fn) — same, discarding the count. Unused. Its doc comment says it
  was not observed to be faster than LDLᵀ.
- Private: `lblt_negative_count(diag, sub_diag)` (inertia of faer's block-diagonal storage),
  `copy_lower_to_upper(mat)`.
- `inverse_lu_inplace(mat, out, buffer)` (fn) — general inverse through partial-pivoting LU.
  Asserts `mat` is square. Unused.
- `self_adjoint_evd_inplace(mat, s, u, buffer)` (fn) — symmetric EVD into the caller's
  `DiagMut`/optional `MatMut`. Panics on failure.

### `src/nalgebra.rs` (feature `nalgebra`)
- `impl MatrixLike, MatrixCreation<E> for DMatrix<E>` and `SMatrix<E, N, M>`. For `SMatrix`,
  `from_fn` asserts that `nrows`/`ncols` equal `N`/`M`.

### `src/ndarray.rs` (feature `ndarray`)
- `impl MatrixLike, MatrixCreation<E> for Array2<E>` (via `Array2::from_shape_fn`).

## Conventions and invariants

- **faer is the backend in use; nalgebra and ndarray are underused.** Every numerical routine
  (inversion, EVD, node counting) exists only for faer `f64` matrices. The nalgebra/ndarray modules
  only implement construction (`from_fn`), and nothing in the workspace enables them.
- **Planned: backend selection through traits.** The aim is to choose between faer, nalgebra and
  ndarray through traits. This has proven hard because the hot loops of the propagators must not
  allocate when they invert or diagonalise. faer supports this through its low-level API:
  callers preallocate scratch space once (`get_*_buffer`) and pass a `MemBuffer` on every call.
  A backend trait would have to describe that "workspace + in-place operation" pattern in a way
  the other backends can also implement. Until then, propagator code calls `cc_matrix_utils::faer`
  directly. Any new linear-algebra routine should follow the same buffer pattern.
- Buffer contract: each `inverse_*_inplace` needs the buffer from its matching `get_*_buffer`,
  created for at least the matrix dimension. A buffer that is too small makes `dyn_stack` panic.
- The symmetric routines assume `mat` is symmetric without checking it. LDLᵀ/LBLᵀ read the lower
  triangle, and `diagonalize` reads the upper one. `out` is fully symmetric on return.
- Errors: failed factorisations/EVDs panic. Under the proposed error-handling policy
  (`workspace.md`) these failures are numerical outcomes, so they would return `Result`.
- `mat` and `out` must not alias. The signatures (`MatRef` + `MatMut`) enforce this.
- Scratch from the buffer: float temporaries that are fully written before being read use
  `temp_mat_uninit`; anything faer may leave partly unwritten (LBLᵀ `sub_diag`) is
  `temp_mat_zeroed`; permutation index arrays use `stack.make_with(dim, |_| 0)`, as faer does
  internally. No `slice::from_raw_parts_mut` over uninitialised memory.
