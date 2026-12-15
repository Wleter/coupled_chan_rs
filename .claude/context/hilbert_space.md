<!-- synced: 35fa421 -->
# hilbert_space

Foundation for writing Hamiltonian matrix elements. A product basis is assembled from typed
subspaces (`SpaceBasis::push_subspace` returns a typed `BasisId<T>`), optionally filtered into a
list of product states (`BasisElements`), and operators are built by giving the matrix element on
only the subspaces the operator acts on (`operator_mel!`, `operator_diag_mel!`). The crate takes
care of the Kronecker deltas on all the other subspaces. Subspace element types are arbitrary
user types, stored type-erased and downcast back through their `BasisId<T>`. The matrix type is
generic over `cc_matrix_utils::MatrixCreation`, though `faer` is the one used in practice.

**Depends on (internal):** `cc_matrix_utils` (`MatrixLike`, `MatrixCreation`) · **Used by:**
`spin_algebra` (`Braket`, `kron_delta`), `cc_system` (`Operator<faer::Mat<f64>>` as the `Operator`
alias, `BasisElementsRef`, `BasisElementIndices`), `atomic_systems` (bases and operators via
`get_filtered_basis` + `operator_mel!`/`operator_diag_mel!`), `cc_problems`, `benches`.

**Features:** `faer`, `nalgebra`, `ndarray`. Each enables the matching optional dependency and
`cc_matrix_utils` feature and re-exports the crate (`hilbert_space::faer`, …). `faer` also enables
the `Operator<faer::Mat<f64>>` methods. All dependents enable `faer` only (`spin_algebra` enables
none). Tests pass both without features and with `--all-features`; backend-specific tests are
feature-gated.

## Files

### `src/lib.rs`
Module declarations and feature-gated re-exports of `faer`/`nalgebra`/`ndarray`.

### `src/space.rs`
Product-basis construction and indexing.
- `DynSubspaceElement` (trait) — `DynClone + Debug + DowncastSync`, blanket-implemented for any
  `Clone + Debug + Send + Sync + 'static`. Anything with these bounds can be a subspace state.
- `SubspaceElement` (struct) — boxed `dyn DynSubspaceElement`; `Deref`s to the box for
  `downcast_ref`.
- `Id` (struct) — untyped subspace index (`pub usize`).
- `BasisId<T>` (struct) — `Id` tagged with the subspace element type. `cast(&SubspaceElement) ->
  T` downcasts and clones, panicking on a type mismatch.
- `SubspaceBasisOf<T>` (struct) — typed list of states for one subspace. `new` panics on an empty
  list. `forget` turns it into an untyped `SubspaceBasis` plus its id; the id is only meaningful
  after `push_subspace`.
- `SubspaceBasis` (struct) — untyped subspace states; `elements`, `size`.
- `SpaceBasis` (struct) — ordered list of subspaces; `pub(crate) subspaces()` exposes them inside
  the crate.
  - `push_subspace(SubspaceBasisOf<T>) -> BasisId<T>` (ids are push indices).
  - `size` (product of subspace sizes), `subspaces_len`.
  - `get_basis()` returns the full product basis, and `get_filtered_basis(f: Fn(SpaceElement) ->
    bool)` the product states that pass `f` (e.g. a fixed total projection). Both return
    `BasisElements` that hold a clone of the `SpaceBasis`.
- `SpaceElement<'a>` (struct) — view of one product state during filtering; `Index<BasisId<T>>`
  gives `&T`.
- `BasisElementIndices` (struct) — per-subspace indices of one product state (`Deref<[usize]>`);
  `index(id, &SpaceBasis) -> &T`.
- `BasisElementIter` (private struct) — enumerates product indices in mixed radix order; `new(&SpaceBasis)`
  is shared by `get_basis` and `get_filtered_basis`.
- `BasisElements` (struct) — owned basis: `pub basis: SpaceBasis`, `pub elements_indices:
  Vec<BasisElementIndices>`. Provides `as_ref`, `len`, `is_empty`, `indices_iter`, plus
  `Index<(usize, Id)>` → `SubspaceElement` and `Index<(usize, BasisId<T>)>` → `T`. `Display` and
  `Debug` print `|state> ` per subspace, one product state per line. Its `len`/`is_empty`/`Index`
  impls delegate to `as_ref()`.
- `BasisElementsRef<'a>` (struct, `Copy`) — borrowed version with the same API. Operators are
  built from this. Private helpers `subspace_element(index, id)` (shared by all `Index` impls)
  and `fmt_element` (shared by `Display`/`Debug`).

### `src/operator.rs`
Operator wrapper, braket helpers and the construction macros.
- `Braket<T>` (struct) — `bra`, `ket`; `new`, `map`, `is_diagonal`.
- `kron_delta([Braket<T>; N]) -> f64` (fn) — `1.0` if every braket is diagonal, `0.0` otherwise.
- `into_variant(Vec<V>, fn(V) -> T)` (fn) — maps a vector through an enum-variant constructor.
  Unused.
- `Operator<M: MatrixLike>` (struct) — newtype over a matrix with `Deref`/`DerefMut`, `new`, `Add`
  and `AddAssign`.
  - With feature `faer`, `Operator<faer::Mat<f64>>` also has: `size` (asserts square), `zeros`,
    `identity`, `transform(U)` = `U O Uᵀ`, `transform_rev(U)` = `Uᵀ O U`. Neither transform is
    used in the workspace.
- `cast_variant!(value, T)` (macro) — `downcast_ref::<T>()`; panics on failure with
  `std::any::type_name::<T>()` (the concrete type, also inside generic code).
- `cast_variants!(a, A, b, B, …)` (macro) — shadows each variable with its downcast. Unused.
- `cast_braket!(braket, T)` (macro) — downcasts both sides of a `Braket<&SubspaceElement>`.
  Only used in tests.
- `operator_mel!(basis, [ids…], |[brakets…]| body)` (macro) — main entry point. Each closure
  argument is a `Braket<T>` already cast through the matching `BasisId<T>` (cloned values). The
  body returns the element for the acting subspaces only.
- `operator_diag_mel!(basis, [ids…], |[states…]| body)` (macro) — diagonal operator; the
  arguments are single cast states.
- `operator_transform_mel!(basis, [ids…], basis_transf, [ids_transf…], |[…], […]| body)`
  (macro) — basis-change matrix between two bases. Each id list must cover all subspaces of its
  basis. Unused outside tests.

### `src/matrix_elements.rs`
Generators of the matrix elements behind the macros, plus the `Operator` constructors.
- `get_mel(elements, action_subspaces, f)` (fn) — returns an `FnMut(i, j) -> E` closure for
  `M::from_fn`. It returns zero unless states `i` and `j` agree on every non-acting subspace, and
  otherwise calls `f` with one `Braket<&SubspaceElement>` per acting subspace. The spectator check
  compares precomputed per-state mixed-radix keys of the non-acting subspaces (private
  `spectator_keys`), one `usize` comparison per element. Indexing is checked. Panics if an action
  id is out of range.
- `get_diagonal_mel(..)` (fn) — zero off the diagonal; `f` gets the states of the acting
  subspaces at `i`.
- `get_transform_mel(elements, elements_transform, ids, ids_transform, f)` (fn) — `f(original
  states at column j, transformed states at row i)`. Asserts that each id list names every
  subspace of its basis exactly once (private `covers_all_subspaces`).
- `Operator::from_mel` / `from_diag_mel` / `from_transform_mel` — build the matrix with
  `MatrixCreation::from_fn`. They take the untyped `[Id; N]`; the macros pass `id.0`.

## Conventions and invariants

- **Index ordering:** product states are enumerated with the *first pushed subspace varying
  fastest* (mixed radix, `BasisElementIter`). Filtering keeps that order.
- **Matrix convention:** entry `(i, j)` = `⟨i|O|j⟩`, with `bra` from row `i` and `ket` from column
  `j`. Hermiticity is not enforced; it is up to the matrix-element closure.
- **Transforms:** `from_transform_mel` gives `T` with rows in the transformed basis and columns in
  the original basis, so `O.transform(&T)` = `T O Tᵀ` expresses `O` in the transformed basis.
- Every operator in a basis has dimension `elements.len()` (number of filtered product states),
  not `SpaceBasis::size()`.
- A `BasisId<T>` is only valid for the `SpaceBasis` it was pushed into. Using it with another basis
  panics in the downcast, or silently picks the wrong subspace if the types happen to match.
- `faer` is the backend in practice. The `faer`-only `Operator` methods carry a todo: combining
  faer/nalgebra/ndarray under one API is hard, so they are specialised. This matches the
  backend-trait situation described in `cc_matrix_utils.md`.
- Tests: `space.rs` checks the mixed-radix order, filtering, every indexing path, formatting and
  panics; `matrix_elements.rs` checks the `get_*mel` closures on full grids without a matrix
  backend (bra = row, Kronecker delta on non-acting subspaces), plus per-backend operator tests;
  `operator.rs` checks `Braket`, `kron_delta`, the macros and the `faer` `Operator` methods.
- Downstream pattern (`atomic_systems`): a basis type pushes its subspaces, keeps the
  `BasisId`s, filters with `get_filtered_basis`, and exposes operator closures
  `|b: BasisElementsRef| operator_mel!(b, [ids], |[..]| …)` for `cc_system` to evaluate per
  angular block.
