<!-- synced: 1123b72 -->
# hilbert_space

Foundation for writing Hamiltonian matrix elements on product spaces. A `FactorSpace` is an
ordered list of factors with labels of arbitrary types (`push_factor` returns a typed
`FactorId<T>`); a `Basis<K>` selects product states and partitions them into blocks by a key.
`FactorOperator`s are basis-independent sums of terms whose parts act on a few factors
(`factor_mel!`, `factor_diag_mel!`), assembled into `faer::Mat<f64>` in a basis; new states
are always a `Basis` (`combined`, `symmetrised`, `eigenstates`), which can become one factor of a space
(`FactorSpace::{replaced, push_basis}`), with operators still written in the original factors. Labels are stored
type-erased and downcast through their handles. faer-only.

**Depends on (internal):** `cc_matrix_utils[faer]` (`faer::diagonalize`); dev: `cc_math_utils`
(`assert_approx_eq!`) · **Used by:** `spin_algebra` (`Braket`, `kron_delta`, bases in
`coupling`), `cc_system` (`Basis`), `atomic_systems`, `cc_calculations`, `problems/*` (through `coupled_chan_rs`), `benches`.

External: `faer` (re-exported), `dyn-clone`, `downcast-rs`.

## Files

### `src/lib.rs`
Module declarations and the `faer` re-export.

### `src/space.rs`
Type-erased label storage and product-state enumeration under `FactorSpace`.
- `DynSubspaceElement` (trait) — blanket impl for `Clone + Debug + Send + Sync + 'static`; any such type can be a label.
- `SubspaceElement` (struct) — boxed `dyn DynSubspaceElement`; `Deref`s to the box for `downcast_ref`; `Debug` forwards to the label.
- `SubspaceBasis` (struct) — labels of one factor; crate-private `new(labels)` (panics "0 size basis is not allowed" on empty), `elements`, `size`.
- `BasisElementIndices` (crate-private struct) — per-factor indices of one product state (`Deref<[usize]>`); `new`; `BasisElementIter` enumerates them (first subspace fastest).
- `BasisElementIter` (private struct) — mixed-radix enumeration.

### `src/operator.rs`
- `Braket<T>` (struct) — `bra`, `ket`; `new`, `map`, `is_diagonal`.
- `kron_delta([Braket<T>; N])` (fn) — `1.0` if every braket is diagonal, else `0.0`.
- `cast_variant!` (macro) — downcast helper panicking with the type name.

### `src/factor_space.rs`
- `FactorKey` (crate-private) — unique per pushed or nested factor (global counter, `next()`); const `UNKNOWN_FACTOR` is the panic message for a key that is not in the space.
- `FactorId<T>` (struct, `Copy`) — typed factor handle (index + key); `erase() -> AnyFactorId`, `cast(&SubspaceElement) -> T` (clone), `cast_ref -> &T`; crate-private `key`.
- `AnyFactorId` (struct, `Copy`) — untyped handle (index + key) for lists of mixed factors.
- `ProductState<'a>` (`Copy`) — one product state, the only way to read labels: `x[id]`, `index_of(id)` (index among the factor's labels), `indices()` (all factors, in the order of the space), `swapped(pairs of AnyFactorId)` (indices with factors exchanged), `space()`; positions are looked up by key, so right in derived spaces. Given by `select`, `Basis::{element, elements, terms}`, `symmetrised`.
- `FactorSpace` (not `Clone`, shared via `Arc`) — ordered factors with their keys; `push_factor(labels)`.
- `FactorSpace::factor_labels(id)` — typed labels of a factor, checks the key; `select(filter, key) -> Basis<K>`, `select_unblocked(filter) -> Basis<()>`.
- `FactorSpace::position(id)` — position of a factor in this space, found by key; crate-private `position_of(AnyFactorId)`, `nested_basis(position)`, `place(index, key) -> Option<FactorPlace>` (`At(position)` or `Inside(position of the nested factor)`, any depth). An id inside a nested factor panics "factor id of a factor inside a nested factor, ..." where a label or position is read.
- `Block<K>` — `key`, `offset`, `range` (state indices in the basis), `len`, `is_empty` (never empty in a `Basis`).
- `Basis<K>` — states of one space in blocks, either product states (from `select`) or combinations of them (from `combined`, `symmetrised`, `eigenstates`); `space`, `blocks`, `len`, `is_empty`, `terms(index)` (product states with coefficients, any basis); only for product states (panic otherwise): `elements` (iterator of `ProductState` in basis order), `element(index)`.
- crate-private: `Combination = Vec<(usize, f64)>`, `Basis::{of_combinations, parts, in_product_states, with_combinations, retain}`, `into_blocks(BTreeMap)`.

### `src/factor_operator.rs`
Operators: basis-independent sums of terms, assembled into `faer::Mat<f64>`.
- `FactorOperator` — sum of private `Term { coef, parts }`; parts act on disjoint factors and are multiplied.
- private `Part { acting, keys, diagonal, mel }` — `PartMel::Symbolic` (closure on brakets), `PartMel::Dense` (matrix on the only acting factor) or `PartMel::Expanded` (`ExpandedPart`, made only by `placed`).
- `zero`, `from_mel([AnyFactorId; N], f)`, `from_diag_mel(..)` — one-term one-part constructors; panic on empty or repeated factors (their being in the space is checked at assembly).
- `from_matrix(id, matrix)` — a matrix on one factor (also a nested one); panics if not square, its size is checked at assembly. With `op.assemble(&basis)` it gives an operator on a factor with the states of `basis`, e.g. on copies of one basis.
- `tensor(&other)` — pairwise products of terms; panics "tensor product of operators acting on a common factor".
- `assemble(&Basis<K>)` (full), `assemble_blocks(&Basis<K>)` (diagonal blocks only), `assemble_between(&Basis<K>, &Basis<L>)` (rectangular, spaces with equal factor keys); for combinations `Uᵀ O V`, assembling only the product states in use (private `matrix_between`, `States`, `UsedElements`), cost linear in the terms.
- private `placed(space)` (operator and `Term`) — called once by every assembling method: positions in `space`, and the parts of a term inside one nested factor merged into one dense part `Uᵀ(A⊗B)U`, by assembling their product in the nested basis (recursive). If the product also acts on other factors or inside other nested ones (parts linked by a common nested factor are joined, private `InnerProduct`), it becomes an `ExpandedPart`. These parts come before the others, so that a zero read from a matrix skips the symbolic elements (3× in shielding). Panics for a term on a nested factor and a factor inside it. Without nested factors the parts and their order are unchanged.
- `factor_matrix(space, factor)` — matrix on one factor alone (all parts must act only on it).
- `Add`, `AddAssign` (concatenate terms), `Mul<f64>` both ways (scale coefficients).
- private `add_elements` — per term, groups ket states by `spectator_keys` excluding the factors of non-diagonal parts, evaluates each bra only within its group (matrices of expanded parts are calculated first, for the states in use), value `coef × Π part` (stops at 0).
- private fn `spectator_keys(subspaces, elements, action_indices)` — mixed-radix key of the non-acting factors.
- private `Part::{on_factor, check_size, expanded_matrix, element}`.
- `factor_mel!([ids], |[brakets]| body)`, `factor_diag_mel!([ids], |[labels]| body)` (macros) — typed one-term operators; casts are built before `body`, so argument names may equal handle names.

### `src/nested_factor.rs`
Factors replaced by one factor made of a basis of them.
- `FactorSpace::subspace(ids: impl IntoIterator<Item = AnyFactorId>) -> FactorSpace` — some factors in the given order, same keys; panics on empty, repeated or unknown ids.
- `FactorSpace::replaced(&Basis<K>, labels: Vec<L>) -> (FactorSpace, FactorId<L>)` — the factors of the basis (any kind) become one nested factor at the position of the first of them; the others keep order and keys, but their positions can change. Panics on a wrong label count, an empty basis, or factors not in the space.
- `FactorSpace::push_basis(&mut self, &Basis<K>, labels) -> FactorId<L>` — appends a nested factor made of a basis of another space. The same inner factors can be in a space only once (panic, checked at any depth by `all_keys`).

### `src/expanded_part.rs` (crate-private)
Parts across nested factors and others (non-separable operators).
- `ExpandedPart { space, operator, bases }` — space of the inner factors and the ordinary ones; `new(outer, acting, operator)`, `matrix(rows, cols) -> ExpandedMatrix`: the distinct states in use as combinations of product states of `space`, then `FactorOperator::matrix_between` (recursive for deeper nesting). Holds a dense matrix between all product states in use.
- `ExpandedMatrix::element(i, j)` — element between the bra `i` and ket `j` of `rows`, `cols`.

### `src/combined_basis.rs`
Bases of combinations of the states of another basis.
- `Basis::combined(states: (key, terms) pairs) -> Basis<K2>` — orthonormal combinations (checked, `1e-12`) of the states, given by index and coefficient; combinations of combinations are expanded in the product states; keeps the given order within a block. Panics on empty terms or out-of-range indices. Private `assert_orthonormal(rows, columns)`, `ORTHONORMAL_TOLERANCE = 1e-12`.
- `Basis::symmetrised(exchange, key) -> Basis<K2>` — `(|x⟩ ± φ(x)|x'⟩)/√2` from `exchange(x) = (partner indices, phase φ(x))`; self-partners have sign `φ(x)`; `key(&block key, sign) -> Option<K2>`, `None` leaves the state out. Panics if `exchange` leaves the block or is not an involution.

### `src/eigenstates.rs`
Eigenstates of an operator in the blocks of a basis.
- `Basis::eigenstates(&operator) -> Eigenstates<K> { basis, energies }` — per block, same keys, ascending energies; any number of factors, any basis; largest component (in the states of the given basis) positive. Elements between blocks are neither calculated nor checked.
- `Eigenstates::truncated(keep(&key, rank, energy))` — drops states and emptied blocks.
- `signed_eigenvectors(matrix)` — eigenvalues and vectors of a matrix with the sign convention (also used by `custom_problem`).

### `src/perturbation.rs`
- `van_vleck(h_p, h_q, v_pq) -> Mat` — second-order correction `M_ij = ½ Σ_k V_ik V_kj [1/(ε_i − ε_k) + 1/(ε_j − ε_k)]` in the basis of `h_p`; diagonalises both Hamiltonians.
- `van_vleck_in_eigenbases(energies_p, energies_q, v_pq)` — the formula alone, for diagonal Hamiltonians.
- Both return zero for empty P or Q and panic on a P–Q gap ≤ `DEGENERACY_TOLERANCE` (relative to the largest |ε|).

## Conventions and invariants

- **Index ordering:** product states are enumerated with the *first pushed factor varying
  fastest* (mixed radix); filtering keeps that order. A `Basis<K>` orders blocks by key
  (`BTreeMap`) and keeps enumeration order within a block.
- Unblocked bases use `select_unblocked` (`K = ()`); clippy denies unit closures as `Ord`
  keys (`unit_return_expecting_ord`), allowed once there.
- **Matrix convention:** entry `(i, j)` = `⟨i|O|j⟩` (bra = row, ket = column). Hermiticity is not
  enforced.
- A `FactorId<T>` and every operator term carry the keys of their factors: valid in the creating
  space and in spaces derived from it that still have the factor; any other use panics. Operators (not
  labels) are also valid if the factor is inside a nested factor.
- Positions of factors can change in derived spaces: read states with handles (`x[id]`, `x.index_of(id)`), and raw
  `x.indices()` only with `space.position(id)`.
- Write large operators as sums of tensor products of single-factor parts (e.g. dipole–dipole): a part inside a nested
  factor and on others is expanded in the product states of all of them, which costs more time and memory.
- faer is the only backend; a backend-agnostic matrix type is RM-3.
- Downstream pattern (`atomic_systems`): push factors, keep the `FactorId`s, expose
  coefficient-free `FactorOperator`s; problems select a blocked `Basis` and assemble.
