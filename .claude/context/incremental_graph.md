<!-- synced: 46e67b0 -->
# incremental_graph

Generic incremental computation: a graph of input nodes and derived nodes
(closures) that computes values on demand, records each computation's reads as dependencies,
and after input changes recomputes only nodes whose dependencies changed. No physics, no
internal dependencies. Entry points: `GraphBuilder`, `Graph::get`/`set`, `derived!`.

**Depends on (internal):** none · **Used by:** `cc_system` (re-exports `Graph`, `GraphBuilder`, `Input`, `Node`, `derived!` at its root).

## Files

### `src/lib.rs`
Crate docs and re-exports.
- `derived!(b, |x, y| body)` / `derived!(b, no_eq, |x, y| body)` (macro) — derived node reading the listed handles, which are shadowed by their `Arc` values in `body`.

### `src/graph.rs`
- `Node<T>` (struct, `Copy`) — typed handle; index plus `GraphId` of the builder.
- `Input<T>` (struct, `Copy`) — input handle; `Into<Node<T>>` for reading.
- `GraphBuilder` — `new`, `input(init)` (`T: PartialEq`), `derived(f)` (early cutoff, `T: PartialEq`), `derived_no_eq(f)`, `build`.
- `Graph` (`Clone`) — `get(node) -> Arc<T>`, `set(input, value)`, `update(input, f)`; private `ensure` (verify or recompute), `recompute`.
- `Cx<'g>` — computation context; `get` records the dependency and asserts the read node is older.
- Private: `GraphId` (global atomic counter), `NodeDef` (compute closure, `eq` fn pointer), `Slot` (value, `changed_at`, `verified_at`, `deps: Arc<[usize]>`), `eq_as`.

## Conventions and invariants

- Pull-based with revisions: `set` with a different value bumps the revision; `ensure` returns
  the node's `changed_at`, re-verifying its recorded deps (stops at the first changed one) and
  recomputing only if one changed after `verified_at`.
- Early cutoff: a recomputed value equal to the old one keeps the old `Arc` and `changed_at`
  (nodes from `input`/`derived`); `derived_no_eq` nodes always count as changed.
- Acyclic by construction: a closure can only capture handles of older nodes; `Cx::get`
  asserts `read index < computed index`. No cycle flag, so a panicking computation leaves no
  inconsistent state behind.
- Graph shape is fixed at `build`; node definitions are shared (`Arc<[NodeDef]>`), slots are
  per clone, so clones are independent and keep the cache (one clone per grid thread).
- Not `salsa`: its clones share one cache, setting an input cancels other handles, and queries are
  static functions.
- `&mut self` throughout, no interior mutability; values are `Send + Sync + 'static` behind
  `Arc<dyn Any>`, downcast through the typed handle.
