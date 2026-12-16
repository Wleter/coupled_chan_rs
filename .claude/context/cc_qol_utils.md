<!-- synced: 3eb8131 -->
# cc_qol_utils

Foundation crate of small non-numerical helpers: generic containers `Composite`/`Pair`, the
insertion-indexed map `HashVec`, the `CloneAny` trait object for type-erased parameters, and the
background-thread `DataSaver`. Several modules are legacy and unused (QOL-4).

**Depends on (internal):** none · **Used by:** `single_chan`, `coupled_chan` (re-exports
`Composite`, `Pair`), `atomic_systems`, `cc_system` (`Composite`, `HashVec`, `CloneAny`),
`cc_calculations` (`DataSaver`, `FileAccess`, `JsonFormat`); declared but unused in
`cc_problems`, `coupled_chan_cli` (WS-3).

External: `anyhow`, `serde`, `serde_json`, `schemars`, `dyn-clone`, `downcast-rs`. No features.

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

### `src/saving.rs`
- `DataSaver<D>` (struct) — writer thread writing a header and one formatted line per `send`; `Drop` joins it (QOL-3, QOL-7).
- `FileAccess` (enum) — `Append`/`Create`; part of the `cc_calculations` input schema.
- `Format<D>` (trait) — `header`, `format_data`.
- `JsonFormat` — JSON Lines; the only format in use. `DatFormat` — unused CSV format (QOL-8).

### `src/potential_loader.rs`
- `PotentialLoader<P>` — legacy, unused.

### `src/problem_selector.rs`
- Legacy, unused (`ProblemSelector`, `problems_impl!`, `get_args`); superseded by `cc_problems::AvailableProblems`.

## Conventions and invariants

- Don't build new code on legacy items; removing them is the author's call.
- `DataSaver` output paths are relative to the process's current directory, not the input file.
