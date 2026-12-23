<!-- synced: 1cd20ef -->
# cc_qol_utils

Foundation crate of small non-numerical helpers: generic containers `Composite`/`Pair`, the
insertion-indexed map `HashVec` and the `CloneAny` trait object for type-erased parameters. Several modules are legacy and unused (QOL-4).

**Depends on (internal):** none · **Used by:** `single_chan`, `coupled_chan` (re-exports
`Composite`, `Pair`), `atomic_systems`, `cc_system` (`Composite`, `HashVec`, `CloneAny`).

External: `anyhow`, `serde`, `dyn-clone`, `downcast-rs`. No features.

## Files

### `src/lib.rs`
- `Composite<P>` (struct) — `Vec` of components; downstream crates implement `Interaction`/`RCoupling` for it.
- `Pair<P, V>` (struct) — two-term counterpart of `Composite`.
- `make_cache!`, `cache_function!` (macros) — legacy, unused memoisation.

### `src/hash_vec.rs`
- `HashVec<Key, Val>` (struct) — `map: Key → index` plus contiguous `vec` of values (QOL-5, QOL-6); `from_hashmap`, `insert`, `mapped`, `modify`, `Index`.

### `src/params.rs`
- `CloneAny` (trait) — `DynClone + DowncastSync`, blanket impl; used by `cc_system` parameters.
- `Params` (struct) — legacy, unused type-keyed bag.

### `src/potential_loader.rs`
- `PotentialLoader<P>` — legacy, unused.

### `src/problem_selector.rs`
- Legacy, unused (`ProblemSelector`, `problems_impl!`, `get_args`); superseded by `cc_problems::AvailableProblems`.

## Conventions and invariants

- Don't build new code on legacy items; removing them is the author's call.
