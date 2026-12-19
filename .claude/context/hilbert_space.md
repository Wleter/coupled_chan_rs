<!-- synced: 7f4da43 -->
# hilbert_space

Foundation for writing Hamiltonian matrix elements. A product basis is assembled from typed
subspaces (`SpaceBasis::push_subspace` returns a typed `BasisId<T>`), optionally filtered into a
list of product states (`BasisElements`), and operators are built by giving the matrix element on
only the acting subspaces (`operator_mel!`, `operator_diag_mel!`); Kronecker deltas on the other
subspaces are handled by the crate. Subspace elements are arbitrary user types, stored
type-erased and downcast through their `BasisId<T>`.

**Depends on (internal):** `cc_matrix_utils` (`MatrixLike`, `MatrixCreation`; `faer::diagonalize`
with `faer`); dev: `cc_math_utils` (`assert_approx_eq!`) · **Used by:**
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
- `BasisElementIter` (private struct) — mixed-radix enumeration over a slice of subspaces.
- `for_each_element(subspaces, f)` (crate-private fn) — calls `f(indices, SpaceElement)` for every product state; shared by `get_filtered_basis` and `FactorSpace::select`.
- `SpaceElement::state(index)` (crate-private) — state of the subspace at a position.
- `BasisElements` (struct) — owned basis (`pub basis`, `pub elements_indices`); `Index<(usize, BasisId<T>)>`, `Display`; delegates to `as_ref()`.
- `BasisElementsRef<'a>` (struct, `Copy`) — borrowed version with the same API; operators are built from it.

### `src/factor_space.rs`
RM-1 basis model (new API next to the old one until the problems are ported).
- `FactorKey` (crate-private) — unique per pushed factor and per transform (global counter, `next()`); `check_factor(keys, index, key)` panics "factor id of another factor space or of a replaced factor".
- `FactorId<T>` (struct, `Copy`) — typed factor handle (index + key); `index()`, `erase() -> AnyFactorId`, `cast(&SubspaceElement) -> T` (clone), `cast_ref -> &T`.
- `AnyFactorId` (struct, `Copy`) — untyped handle (index + key) for lists of mixed factors.
- `ProductLabels<'a>` — labels of one product state given to `select`'s filter/key; `Index<FactorId<T>>` checks the key.
- `FactorSpace` (not `Clone`, shared via `Arc`) — factor keys plus ordered factors (`SubspaceBasis`); `push_factor(labels)`, `push_basis(&Basis<K>) -> FactorId<InnerState>` (basis states as one factor, basis order), `factors`, `size`, `label(indices, id)` (checks the key), `factor_labels(id)` (typed labels of one factor, checks the key), `select(filter, key) -> Basis<K>` (`K: Ord`), `select_unblocked(filter) -> Basis<()>`; crate-private `keys`, `replace_factor` (both faer; `AnyFactorId::key` too).
- `InnerState` — label of a basis factor: `Arc<FactorSpace>` + `Arc<BasisElementIndices>` (cheap clone for `factor_mel!`); `space`, `indices`, `Index<FactorId<T>>` (inner labels, checks the inner key, so `p[pair][s]`), `PartialEq` (same space by pointer, same indices), `Debug` (inner labels only).
- `Block<K>` — `key`, `offset`, `elements`, `len`, `is_empty` (never empty in a `Basis`).
- `Basis<K>` — `Arc<FactorSpace>` plus blocks; `space`, `blocks`, `len`, `is_empty`, `elements` (basis order), `element(index)`; `Index<(usize, FactorId<T>)>`.

### `src/factor_operator.rs` (feature `faer`)
RM-1 operators: basis-independent sums of terms, assembled into `faer::Mat<f64>`.
- `FactorOperator` (`Clone`, `Default`, `Debug` lists terms as `coef * diag[..] ⊗ dense[..]`) — private `Term { coef, parts }`, parts on disjoint factors multiplied; private `Part { acting, keys, diagonal, mel }`, `PartMel::Symbolic(Arc<dyn Fn(&[Braket<&SubspaceElement>]) -> f64>)` or `PartMel::Dense { matrix, strides }` (matrix on product states of the acting factors, first fastest).
- `zero`, `from_mel([AnyFactorId; N], f)`, `from_diag_mel(..)` — one-term one-part constructors; panic on empty or repeated factor positions (keys are checked at assembly).
- `lifted(outer_space, FactorId<InnerState>)` — operator on the inner space → one dense part on the basis factor (matrix in the inner basis, read back from the factor's labels); cross terms between basis factors via `tensor` of lifted operators.
- `tensor(&other)` — pairwise products of terms; panics "tensor product of operators acting on a common factor".
- `transformed(old_space, &FactorTransform)` — parts on the transformed factor become `Dense(Tᵀ A T)` (`T = U` on that factor, identity on the part's others) under the transform's new key; other parts unchanged (needs orthonormal `U`). Multi-factor parts check the transform's dense limit.
- `assemble(&Basis<K>)` (full), `assemble_blocks(&Basis<K>)` (diagonal blocks only), `assemble_between(&Basis<K>, &Basis<L>)` (rectangular, spaces with equal factor keys).
- `assemble_transformed(&TransformedBasis)`, `assemble_transformed_blocks(..)` — `Uᵀ O U` via private `combined_elements`: assembles only the underlying states the rows/cols use, then `O V` and `Uᵀ(O V)` with the sparse terms (cost linear in terms).
- `factor_matrix(space, factor)` — matrix on one factor alone (all parts must act only on it).
- `Add`, `AddAssign` (concatenate terms), `Mul<f64>` both ways (scale coefficients).
- private `add_elements` — per term, groups ket states by `spectator_keys` excluding the factors of non-diagonal parts, evaluates each bra only within its group, value `coef × Π part` (stops at 0).
- private `Part::{check, element, dense_matrix, transformed}`, fn `transform_rows` (applies `Uᵀ` to one mixed-radix digit of the rows via `TransformMatrix::dot_column`; `O(N'·N·n)` dense, `O(N'·N·terms per column)` sparse).
- `factor_mel!([ids], |[brakets]| body)`, `factor_diag_mel!([ids], |[labels]| body)` (macros) — typed one-term operators; casts are built before `body`, so argument names may equal handle names (unlike `operator_mel!`).

### `src/factor_transform.rs` (feature `faer`)
- `FactorTransform<L>` — factor, new key (generated in `new`, shared by the transformed space and operators), matrix `U` (columns = new states in the old ones), labels, optional dense limit; `new(id, U, labels)` (dense), `sparse(space, id, Vec<TransformedState<L>>)` (column terms, duplicates summed; panics on empty states, terms outside the factor, or non-orthonormal columns beyond `ORTHONORMAL_TOLERANCE = 1e-12`, checked only over overlapping column pairs by private `assert_orthonormal`), `eigen(space, id, operator, block, label)` (per-block eigenvectors via `cc_matrix_utils::faer::diagonalize`, ascending rank, `label` returns `Option` to truncate, largest component made positive; dense), `with_dense_limit(max_states)`, `factor`, `to_matrix` (dense copy of `U`), `labels`; crate-private `matrix() -> &TransformMatrix`, `new_key`, `dense_limit`.
- crate-private enum `TransformMatrix { Dense(Mat), Sparse { rows, columns: Vec<Vec<(usize, f64)>> } }` — `nrows`, `ncols`, `dot_column(k, f) = Σ_i U[i,k] f(i)` (sparse visits only the terms).
- `FactorSpace::transformed(&transform) -> (FactorSpace, FactorId<L>)` — factor replaced under the transform's key, others keep theirs.

### `src/product_transform.rs` (feature `faer`)
RM-1 product-level transforms (no product structure afterwards; operators assembled underneath and transformed).
- `TransformedState<L>` (pub `label`, `terms: Vec<(usize, f64)>` = underlying basis index + coefficient), `new`.
- `TransformedBlock<K, L>` — `key`, `offset`, `states`, `len`, `is_empty`.
- `TransformedBasis<K, L>` — space, flattened underlying `elements`, blocks by key of the new labels; `space`, `elements`, `blocks`, `len`, `is_empty`, `states`, `state(index)`. Orthonormality not checked.
- `Basis::transformed(states, key) -> TransformedBasis` — panics on empty terms or out-of-range indices. Block selection = which states are passed (one symmetry) vs. symmetry in the key (all).
- `Basis::symmetrised_states(exchange) -> Vec<TransformedState<Symmetrised>>` — `exchange(x) = (partner indices, phase φ(x))`; pairs give `(|x⟩ ± φ(x)|x'⟩)/√2` (σ = +1 then −1, first partner = smaller basis index), self-partners `|x⟩` with σ = φ(x); panics if a partner is outside the basis or `exchange` is not an involution (`φ(x)φ(x') = 1` to 1e-12).
- `Symmetrised` (pub `state` = first partner's basis index, `sign` = ±1).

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
- `get_mel(elements, action_subspaces, f)` (fn) — `FnMut(i, j)` for `from_fn`; zero unless spectators agree.
- `spectator_keys(subspaces, elements, action_indices)` (crate-private fn) — mixed-radix key of the non-acting subspaces; shared by `get_mel` and `FactorOperator`.
- `get_diagonal_mel(..)` (fn) — zero off the diagonal; `f` gets the acting states at `i`.
- `get_transform_mel(..)` (fn) — `f(original states at column j, transformed states at row i)`; id lists must cover each basis (private `covers_all_subspaces`).
- `Operator::from_mel` / `from_diag_mel` / `from_transform_mel` — build via `MatrixCreation::from_fn` from untyped `[Id; N]`.

## Conventions and invariants

- **Index ordering:** product states are enumerated with the *first pushed subspace varying
  fastest* (mixed radix); filtering keeps that order. A `Basis<K>` orders blocks by key
  (`BTreeMap`) and keeps enumeration order within a block.
- Unblocked bases use `select_unblocked` (`K = ()`); clippy denies unit closures as `Ord`
  keys (`unit_return_expecting_ord`), allowed once there.
- **Matrix convention:** entry `(i, j)` = `⟨i|O|j⟩` (bra = row, ket = column). Hermiticity is not
  enforced.
- **Transforms:** `from_transform_mel` gives `T` with rows in the transformed and columns in the
  original basis, so `O.transform(&T)` expresses `O` in the transformed basis.
- Operator dimension is `elements.len()` (filtered states), not `SpaceBasis::size()`.
- A `BasisId<T>` is valid only for the `SpaceBasis` it was pushed into; with another basis it
  panics or silently picks a wrong subspace of the same type. A `FactorId<T>` and every
  operator term carry the keys of their factors: valid in the creating space and in spaces
  derived by transforming other factors; any other use panics.
- `faer` is the backend in practice; the `faer`-only `Operator` methods mirror the backend-trait
  situation in `cc_matrix_utils.md`.
- Downstream pattern (`atomic_systems`): push subspaces, keep the `BasisId`s, filter with
  `get_filtered_basis`, expose closures `|b: BasisElementsRef| operator_mel!(b, [ids], …)` that
  `cc_system` evaluates per angular block.
- Tests cover enumeration order, filtering, indexing, formatting, the `get_*mel` closures, the
  macros and the per-backend `Operator` methods.
