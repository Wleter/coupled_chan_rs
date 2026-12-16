<!-- synced: 35fa421 -->
# hilbert_space

Foundation for writing Hamiltonian matrix elements. A product basis is assembled from typed
subspaces (`SpaceBasis::push_subspace` returns a typed `BasisId<T>`), optionally filtered into a
list of product states (`BasisElements`), and operators are built by giving the matrix element on
only the acting subspaces (`operator_mel!`, `operator_diag_mel!`); Kronecker deltas on the other
subspaces are handled by the crate. Subspace elements are arbitrary user types, stored
type-erased and downcast through their `BasisId<T>`.

**Depends on (internal):** `cc_matrix_utils` (`MatrixLike`, `MatrixCreation`) · **Used by:**
`spin_algebra` (`Braket`, `kron_delta`), `cc_system` (`Operator<faer::Mat<f64>>`,
`BasisElementsRef`, `BasisElementIndices`), `atomic_systems`, `cc_problems`, `benches`.

**Features:** `faer`, `nalgebra`, `ndarray` — enable the matching optional dependency and
`cc_matrix_utils` feature and re-export the crate; `faer` also enables the
`Operator<faer::Mat<f64>>` methods. Dependents enable `faer` only (`spin_algebra` none).

## Files

### `src/lib.rs`
Module declarations and feature-gated re-exports of `faer`/`nalgebra`/`ndarray`.

### `src/space.rs`
Product-basis construction and indexing.
- `DynSubspaceElement` (trait) — blanket impl for `Clone + Debug + Send + Sync + 'static`; any such type can be a subspace state.
- `SubspaceElement` (struct) — boxed `dyn DynSubspaceElement`; `Deref`s to the box for `downcast_ref`.
- `Id` (struct) — untyped subspace index (`pub usize`).
- `BasisId<T>` (struct) — `Id` tagged with the element type; `cast` downcasts and clones (panics on mismatch).
- `SubspaceBasisOf<T>` (struct) — typed states of one subspace; `forget` → untyped `SubspaceBasis` + id (HS-1).
- `SubspaceBasis` (struct) — untyped subspace states; `elements`, `size`.
- `SpaceBasis` (struct) — ordered subspaces; `push_subspace`, `size`, `subspaces_len`, `get_basis`, `get_filtered_basis(f)`.
- `SpaceElement<'a>` (struct) — view of one product state during filtering; `Index<BasisId<T>>` → `&T`.
- `BasisElementIndices` (struct) — per-subspace indices of one product state (`Deref<[usize]>`).
- `BasisElementIter` (private struct) — mixed-radix enumeration shared by `get_basis`/`get_filtered_basis`.
- `BasisElements` (struct) — owned basis (`pub basis`, `pub elements_indices`); `Index<(usize, BasisId<T>)>`, `Display`; delegates to `as_ref()`.
- `BasisElementsRef<'a>` (struct, `Copy`) — borrowed version with the same API; operators are built from it.

### `src/operator.rs`
Operator wrapper, braket helpers and the construction macros.
- `Braket<T>` (struct) — `bra`, `ket`; `new`, `map`, `is_diagonal`.
- `kron_delta([Braket<T>; N])` (fn) — `1.0` if every braket is diagonal, else `0.0`.
- `into_variant` (fn) — maps a vector through an enum-variant constructor (unused, HS-2).
- `Operator<M: MatrixLike>` (struct) — matrix newtype with `Deref`/`DerefMut`, `Add`, `AddAssign`.
- `Operator<faer::Mat<f64>>` (feature `faer`) — `size`, `zeros`, `identity`, `transform(U)` = `U O Uᵀ`, `transform_rev(U)` = `Uᵀ O U`.
- `cast_variant!`, `cast_variants!`, `cast_braket!` (macros) — downcast helpers panicking with the type name.
- `operator_mel!(basis, [ids…], |[brakets…]| body)` (macro) — main entry point; closure gets cast `Braket<T>`s of acting subspaces.
- `operator_diag_mel!(basis, [ids…], |[states…]| body)` (macro) — diagonal operator from single cast states.
- `operator_transform_mel!(basis, [ids…], basis_transf, [ids_transf…], |[…], […]| body)` (macro) — basis-change matrix.

### `src/matrix_elements.rs`
Matrix-element generators behind the macros, plus the `Operator` constructors.
- `get_mel(elements, action_subspaces, f)` (fn) — `FnMut(i, j)` for `from_fn`; zero unless spectators agree (private `spectator_keys`).
- `get_diagonal_mel(..)` (fn) — zero off the diagonal; `f` gets the acting states at `i`.
- `get_transform_mel(..)` (fn) — `f(original states at column j, transformed states at row i)`; id lists must cover each basis (private `covers_all_subspaces`).
- `Operator::from_mel` / `from_diag_mel` / `from_transform_mel` — build via `MatrixCreation::from_fn` from untyped `[Id; N]`.

## Conventions and invariants

- **Index ordering:** product states are enumerated with the *first pushed subspace varying
  fastest* (mixed radix); filtering keeps that order.
- **Matrix convention:** entry `(i, j)` = `⟨i|O|j⟩` (bra = row, ket = column). Hermiticity is not
  enforced.
- **Transforms:** `from_transform_mel` gives `T` with rows in the transformed and columns in the
  original basis, so `O.transform(&T)` expresses `O` in the transformed basis.
- Operator dimension is `elements.len()` (filtered states), not `SpaceBasis::size()`.
- A `BasisId<T>` is valid only for the `SpaceBasis` it was pushed into; with another basis it
  panics or silently picks a wrong subspace of the same type.
- `faer` is the backend in practice; the `faer`-only `Operator` methods mirror the backend-trait
  situation in `cc_matrix_utils.md`.
- Downstream pattern (`atomic_systems`): push subspaces, keep the `BasisId`s, filter with
  `get_filtered_basis`, expose closures `|b: BasisElementsRef| operator_mel!(b, [ids], …)` that
  `cc_system` evaluates per angular block.
- Tests cover enumeration order, filtering, indexing, formatting, the `get_*mel` closures, the
  macros and the per-backend `Operator` methods.
