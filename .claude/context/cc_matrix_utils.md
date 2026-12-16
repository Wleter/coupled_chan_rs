<!-- synced: f9c761a -->
# cc_matrix_utils

Foundation crate for dense linear algebra: two minimal backend traits (`MatrixLike`,
`MatrixCreation`) with faer/nalgebra/ndarray impls, and faer-only allocation-free routines for
symmetric inversion (LDLᵀ, Bunch–Kaufman LBLᵀ, LU) and symmetric eigendecomposition that take
scratch space from a preallocated `MemBuffer`. In practice a faer helper library for the
multi-channel propagators' hot loops.

**Depends on (internal):** none (dev: `cc_math_utils`) · **Used by:** `hilbert_space`
(`MatrixLike`, `MatrixCreation`), `cc_propagator[multi_channel]` (buffers,
`inverse_ldlt_inplace[_nodes]`, `self_adjoint_evd_inplace`), `coupled_chan` (`diagonalize`).

**Features:** `faer`, `nalgebra`, `ndarray` (optional, off by default), each gating the module of
the same name. `cc_propagator` and `coupled_chan` enable `faer`; `nalgebra`/`ndarray` are reachable
only through `hilbert_space` features nobody enables (check with `--all-features`; MATU-3).

## Files

### `src/lib.rs`
Feature-gated module declarations and the backend traits.
- `MatrixLike` (trait) — empty marker trait; the bound on `hilbert_space::Operator<M>`.
- `MatrixCreation<E>` (trait, `: MatrixLike`) — `from_fn(nrows, ncols, f)`; the only backend-generic operation.

### `src/faer.rs` (feature `faer`)
Trait impls for `Mat<E>` plus `f64`-only in-place routines on faer's low-level API.
- `impl MatrixLike, MatrixCreation<E> for Mat<E>`.
- `diagonalize(mat)` (fn) — allocating symmetric EVD → `(eigenvalues ascending, eigenvectors)`.
- `get_ldlt_inverse_buffer` / `get_lblt_inverse_buffer` / `get_lu_inverse_buffer` / `get_self_adjoint_evd_buffer` (fns) — `MemBuffer` for the matching routine at a given size.
- `inverse_ldlt_inplace_nodes(mat, out, buffer) -> u64` (fn) — symmetric inverse via unpivoted LDLᵀ, returns negative-eigenvalue count (MATU-1).
- `inverse_ldlt_inplace(mat, out, buffer)` (fn) — same without the count; used by the propagators.
- `inverse_lblt_inplace_nodes` / `inverse_lblt_inplace` (fns) — same via pivoted Bunch–Kaufman LBLᵀ (unused).
- `inverse_lu_inplace(mat, out, buffer)` (fn) — general inverse via partial-pivoting LU (unused).
- `self_adjoint_evd_inplace(mat, s, u, buffer)` (fn) — symmetric EVD into caller's `DiagMut` / optional `MatMut`.
- `copy_lower_to_upper(mat)` (fn) — mirrors the lower triangle of a square matrix.
- Private: `lblt_negative_count` (inertia of faer's block diagonal).

### `src/nalgebra.rs` (feature `nalgebra`)
- `impl MatrixLike, MatrixCreation<E> for DMatrix<E>` and `SMatrix<E, N, M>`.

### `src/ndarray.rs` (feature `ndarray`)
- `impl MatrixLike, MatrixCreation<E> for Array2<E>`.

## Conventions and invariants

- faer is the only backend with numerical routines; nalgebra/ndarray only implement `from_fn`.
- Planned: backend selection through traits. Blocker: the propagators' hot loops must not
  allocate, so a trait would have to express faer's "preallocated workspace + in-place op"
  pattern. Until then callers use `cc_matrix_utils::faer` directly; new routines should follow
  the same buffer pattern.
- Node counting: negative `D` entries of LDLᵀ = negative eigenvalues (Sylvester's law of inertia).
- Buffer contract: each `inverse_*_inplace` needs its matching `get_*_buffer` of at least the
  matrix dimension (too small → `dyn_stack` panic).
- Symmetry is assumed, not checked: LDLᵀ/LBLᵀ read the lower triangle, `diagonalize` the upper;
  `out` is fully symmetric on return.
- Failed factorisations/EVDs panic (MATU-2).
- Scratch: fully-written temporaries use `temp_mat_uninit`, possibly partly-unwritten ones (LBLᵀ
  `sub_diag`) `temp_mat_zeroed`; no `from_raw_parts_mut` over uninitialised memory.
- Tests cover the faer routines only (inverses, node counts, EVDs on known spectra).
