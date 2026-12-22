<!-- synced: afc2ee8 -->
# hilbert_space

Foundation for writing Hamiltonian matrix elements on product spaces. A `FactorSpace` is an
ordered list of factors with labels of arbitrary types (`push_factor` returns a typed
`FactorId<T>`); a `Basis<K>` selects product states and partitions them into blocks by a key.
`FactorOperator`s are basis-independent sums of terms whose parts act on a few factors
(`factor_mel!`, `factor_diag_mel!`), assembled into `faer::Mat<f64>` in a basis; factors and
whole bases can be transformed (`FactorTransform`, `TransformedBasis`). Labels are stored
type-erased and downcast through their handles. faer-only (RM-1 6f-iv).

**Depends on (internal):** `cc_matrix_utils[faer]` (`faer::diagonalize`); dev: `cc_math_utils`
(`assert_approx_eq!`) · **Used by:** `spin_algebra` (`Braket`, `kron_delta`, factor transforms in
`coupling`), `cc_system` (`Basis`), `atomic_systems`, `cc_calculations`, `cc_problems`, `benches`.

External: `faer` (re-exported), `dyn-clone`, `downcast-rs`.

## Files

### `src/lib.rs`
Module declarations and the `faer` re-export.

### `src/space.rs`
Type-erased label storage and product-state enumeration under `FactorSpace`.
- `DynSubspaceElement` (trait) — blanket impl for `Clone + Debug + Send + Sync + 'static`; any such type can be a label.
- `SubspaceElement` (struct) — boxed `dyn DynSubspaceElement`; `Deref`s to the box for `downcast_ref`; `Debug` forwards to the label.
- `SubspaceBasis` (struct) — labels of one factor; crate-private `new(labels)` (panics "0 size basis is not allowed" on empty), `elements`, `size`.
- `BasisElementIndices` (struct) — per-factor indices of one product state (`Deref<[usize]>`); crate-private `new`.
- `for_each_element(subspaces, f)` (crate-private fn) — calls `f(indices, SpaceElement)` for every product state in enumeration order; used by `FactorSpace::select`.
- `SpaceElement<'a>` (crate-private struct) — states of one product state; `state(index)`.
- `BasisElementIter` (private struct) — mixed-radix enumeration.

### `src/operator.rs`
- `Braket<T>` (struct) — `bra`, `ket`; `new`, `map`, `is_diagonal`.
- `kron_delta([Braket<T>; N])` (fn) — `1.0` if every braket is diagonal, else `0.0`.
- `cast_variant!` (macro) — downcast helper panicking with the type name.

### `src/factor_space.rs`
- `FactorKey` (crate-private) — unique per pushed factor and per transform (global counter, `next()`); `check_factor(keys, index, key)` panics "factor id of another factor space or of a replaced factor".
- `FactorId<T>` (struct, `Copy`) — typed factor handle (index + key); `index()`, `erase() -> AnyFactorId`, `cast(&SubspaceElement) -> T` (clone), `cast_ref -> &T`; crate-private `key`.
- `AnyFactorId` (struct, `Copy`) — untyped handle (index + key) for lists of mixed factors.
- `ProductLabels<'a>` — labels of one product state given to `select`'s filter/key; `Index<FactorId<T>>` checks the key.
- `FactorSpace` (not `Clone`, shared via `Arc`) — factor keys plus ordered factors (`SubspaceBasis`); `push_factor(labels)`, `push_basis(&Basis<K>) -> FactorId<InnerState>` (basis states as one factor, basis order), `factors`, `size`, `label(indices, id)` (checks the key), `factor_labels(id)` (typed labels of one factor, checks the key), `select(filter, key) -> Basis<K>` (`K: Ord`), `select_unblocked(filter) -> Basis<()>`; crate-private `keys`, `replace_factor`.
- `InnerState` — label of a basis factor: `Arc<FactorSpace>` + `Arc<BasisElementIndices>` (cheap clone for `factor_mel!`); `space`, `indices`, `Index<FactorId<T>>` (inner labels, checks the inner key, so `p[pair][s]`), `PartialEq` (same space by pointer, same indices), `Debug` (inner labels only).
- `Block<K>` — `key`, `offset`, `elements`, `len`, `is_empty` (never empty in a `Basis`).
- `Basis<K>` — `Arc<FactorSpace>` plus blocks; `space`, `blocks`, `len`, `is_empty`, `elements` (basis order), `element(index)`; `Index<(usize, FactorId<T>)>`.

### `src/factor_operator.rs`
Operators: basis-independent sums of terms, assembled into `faer::Mat<f64>`.
- `FactorOperator` (`Clone`, `Default`, `Debug` lists terms as `coef * diag[..] ⊗ dense[..]`) — private `Term { coef, parts }`, parts on disjoint factors multiplied; private `Part { acting, keys, diagonal, mel }`, `PartMel::Symbolic(Arc<dyn Fn(&[Braket<&SubspaceElement>]) -> f64>)` or `PartMel::Dense { matrix, strides }` (matrix on product states of the acting factors, first fastest).
- `zero`, `from_mel([AnyFactorId; N], f)`, `from_diag_mel(..)` — one-term one-part constructors; panic on empty or repeated factor positions (keys are checked at assembly).
- `lifted(outer_space, FactorId<InnerState>)` — operator on the inner space → one dense part on the basis factor (matrix in the inner basis, read back from the factor's labels); cross terms between basis factors via `tensor` of lifted operators.
- `tensor(&other)` — pairwise products of terms; panics "tensor product of operators acting on a common factor".
- `transformed(old_space, &FactorTransform)` — parts on the transformed factor become `Dense(Tᵀ A T)` (`T = U` on that factor, identity on the part's others) under the transform's new key; other parts unchanged (needs orthonormal `U`). Multi-factor parts check the transform's dense limit.
- `assemble(&Basis<K>)` (full), `assemble_blocks(&Basis<K>)` (diagonal blocks only), `assemble_between(&Basis<K>, &Basis<L>)` (rectangular, spaces with equal factor keys).
- `assemble_transformed(&TransformedBasis)`, `assemble_transformed_blocks(..)`, `assemble_transformed_between(&bra, &ket)` (rectangular, two transformed bases of spaces with equal factor keys, each with its own underlying basis) — `Uᵀ O V` via private `combined_elements` (+ fn `used_elements` → `UsedElements`): assembles only the underlying states the rows/cols use, then `O V` and `Uᵀ(O V)` with the sparse terms (cost linear in terms).
- `factor_matrix(space, factor)` — matrix on one factor alone (all parts must act only on it).
- `Add`, `AddAssign` (concatenate terms), `Mul<f64>` both ways (scale coefficients).
- private `add_elements` — per term, groups ket states by `spectator_keys` excluding the factors of non-diagonal parts, evaluates each bra only within its group, value `coef × Π part` (stops at 0).
- private fn `spectator_keys(subspaces, elements, action_indices)` — mixed-radix key of the non-acting factors.
- private `Part::{check, element, dense_matrix, transformed}`, fn `transform_rows` (applies `Uᵀ` to one mixed-radix digit of the rows via `TransformMatrix::dot_column`; `O(N'·N·n)` dense, `O(N'·N·terms per column)` sparse).
- `factor_mel!([ids], |[brakets]| body)`, `factor_diag_mel!([ids], |[labels]| body)` (macros) — typed one-term operators; casts are built before `body`, so argument names may equal handle names.
- Tests: assembly (full, diagonal, blocks, between bases) against brute-force references written from the label constants, plus algebra, transforms, lifting and panics.

### `src/factor_transform.rs`
- `FactorTransform<L>` — factor, new key (generated in `new`, shared by the transformed space and operators), matrix `U` (columns = new states in the old ones), labels, optional dense limit; `new(id, U, labels)` (dense), `sparse(space, id, Vec<TransformedState<L>>)` (column terms, duplicates summed; panics on empty states, terms outside the factor, or non-orthonormal columns beyond `ORTHONORMAL_TOLERANCE = 1e-12`, checked only over overlapping column pairs by private `assert_orthonormal`), `eigen(space, id, operator, block, label)` (per-block eigenvectors via `cc_matrix_utils::faer::diagonalize`, ascending rank, `label` returns `Option` to truncate, largest component made positive; dense), `with_dense_limit(max_states)`, `factor`, `to_matrix` (dense copy of `U`), `labels`; crate-private `matrix() -> &TransformMatrix`, `new_key`, `dense_limit`.
- crate-private enum `TransformMatrix { Dense(Mat), Sparse { rows, columns: Vec<Vec<(usize, f64)>> } }` — `nrows`, `ncols`, `dot_column(k, f) = Σ_i U[i,k] f(i)` (sparse visits only the terms).
- `FactorSpace::transformed(&transform) -> (FactorSpace, FactorId<L>)` — factor replaced under the transform's key, others keep theirs.

### `src/product_transform.rs`
Product-level transforms (no product structure afterwards; operators assembled underneath and transformed).
- `TransformedState<L>` (pub `label`, `terms: Vec<(usize, f64)>` = underlying basis index + coefficient), `new`.
- `TransformedBlock<K, L>` — `key`, `offset`, `states`, `len`, `is_empty`.
- `TransformedBasis<K, L>` — space, flattened underlying `elements`, blocks by key of the new labels; `space`, `elements`, `blocks`, `len`, `is_empty`, `states`, `state(index)`. Orthonormality not checked.
- `Basis::transformed(states, key) -> TransformedBasis` — panics on empty terms or out-of-range indices. Block selection = which states are passed (one symmetry) vs. symmetry in the key (all).
- `Basis::symmetrised_states(exchange) -> Vec<TransformedState<Symmetrised>>` — `exchange(x) = (partner indices, phase φ(x))`; pairs give `(|x⟩ ± φ(x)|x'⟩)/√2` (σ = +1 then −1, first partner = smaller basis index), self-partners `|x⟩` with σ = φ(x); panics if a partner is outside the basis or `exchange` is not an involution (`φ(x)φ(x') = 1` to 1e-12).
- `Symmetrised` (pub `state` = first partner's basis index, `sign` = ±1).

### `src/perturbation.rs`
- `van_vleck(h_p, h_q, v_pq) -> Mat` — second-order Van Vleck correction `M_ij = ½ Σ_k V_ik V_kj [1/(ε_i − ε_k) + 1/(ε_j − ε_k)]` in the basis of `h_p`: both Hamiltonians diagonalised densely (`diagonalize`), formula in the eigenbases, back-transformed with `U_P`; the formula alone is `van_vleck_in_eigenbases(energies_p, energies_q, v_pq)` (no diagonalisation, `O(|P|² |Q|)`, for Hamiltonians known to be diagonal); zero if P or Q is empty (skips `faer`'s empty eigendecomposition, MATU-4); panics on shape mismatch or a P–Q gap ≤ `DEGENERACY_TOLERANCE` (1e-10) × largest |ε|. Matrix-level: callers assemble `h_p`, `h_q`, `v_pq` (e.g. `assemble_transformed(_between)`). Tests: eigenvalues of `h_p + λ² M` (also for `van_vleck_in_eigenbases` with diagonal `h`) vs exact diagonalisation (error ∝ λ⁴, 2e-6 at λ = 0.1), covariance under rotations of P and Q, empty Q, panics.

## Conventions and invariants

- **Index ordering:** product states are enumerated with the *first pushed factor varying
  fastest* (mixed radix); filtering keeps that order. A `Basis<K>` orders blocks by key
  (`BTreeMap`) and keeps enumeration order within a block.
- Unblocked bases use `select_unblocked` (`K = ()`); clippy denies unit closures as `Ord`
  keys (`unit_return_expecting_ord`), allowed once there.
- **Matrix convention:** entry `(i, j)` = `⟨i|O|j⟩` (bra = row, ket = column). Hermiticity is not
  enforced.
- A `FactorId<T>` and every operator term carry the keys of their factors: valid in the creating
  space and in spaces derived by transforming other factors; any other use panics.
- faer is the only backend; a backend-agnostic matrix type is RM-3.
- Downstream pattern (`atomic_systems`): push factors, keep the `FactorId`s, expose
  coefficient-free `FactorOperator`s; problems select a blocked `Basis` and assemble.
