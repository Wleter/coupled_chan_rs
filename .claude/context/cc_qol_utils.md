<!-- synced: 3eb8131 -->
# cc_qol_utils

Foundation crate of small non-numerical helpers. The live parts are the generic containers
`Composite`/`Pair`, which other crates give `Interaction`/`RCoupling` impls; the insertion-ordered
map `HashVec` used by `cc_system::System`; the `CloneAny` trait object used for type-erased
parameter values; and the background-thread `DataSaver`. Several modules are **legacy and
unused** (marked below), left over from when problems were run from CLI arguments. Depends on
`anyhow`, `serde`, `serde_json`, `schemars`, `dyn-clone` and `downcast-rs`.

**Depends on (internal):** none · **Used by:** `single_chan`, `coupled_chan` (re-export
`Composite`, `Pair`), `atomic_systems` (`Composite`, `Pair`), `cc_system` (`Composite`, `HashVec`,
`CloneAny`), `cc_calculations` (`DataSaver`, `FileAccess`, `JsonFormat` in
`calculations/dependence.rs`). `cc_problems` and `coupled_chan_cli` declare the dependency but do
not use it.

**Features:** none.

## Files

### `src/lib.rs`
Module declarations, the generic containers and the caching macros.
- `Composite<P>` (struct) — `pub components: Vec<P>`; `new`, `add_component` (chaining). Sum-like
  container; downstream crates implement `Interaction`/`RCoupling` for it.
- `Pair<P, V>` (struct) — `pub first`, `pub second`; `new`. Two-term counterpart of `Composite`.
- `make_cache!` (macro, exported) — **legacy, unused.** Declares a `HashMap` named by the caller
  and evaluates a body that can use it.
- `cache_function!` (macro, exported) — **legacy, unused.** Memoises a function call or a
  `|[args]|` closure in a cache made by `make_cache!`. The result type must be `Copy`, and the
  function-call arm `return`s from the enclosing function or closure on a cache hit.

### `src/hash_vec.rs`
- `HashVec<Key, Val>` (struct) — `pub map: HashMap<Key, usize>` plus `pub vec: Vec<Val>`: a map
  whose values are stored contiguously, so callers can iterate or mutate them by index. Both
  fields are public, so callers can break the map↔vec consistency.
  - `from_hashmap`, `extend`, `insert` (insert replaces the value of an existing key), `mapped`
    (same keys, mapped values), `modify` (`anyhow::Result`, errors if the key is missing),
    `Index<&S>` (panics if the key is missing).
  - `extend_sep(keys, values)` — unused and buggy; see the todo list.
  - In use: `from_hashmap`, `mapped`, direct access to `.vec` (in `cc_system`).

### `src/params.rs`
- `CloneAny` (trait) — `DynClone + DowncastSync`, blanket-implemented for every
  `T: Clone + Send + Sync + 'static`. A cloneable, downcastable trait object. Used by
  `cc_system::parameters`/`param_modifications`.
- `Params` (struct) — **legacy, unused.** Type-keyed bag (`TypeId → Box<dyn CloneAny>`) with
  `insert`/`remove`/`get`/`get_mut`. Its docs mention "with given name", but lookup is by type only.

### `src/saving.rs`
Streaming result output from a dedicated writer thread.
- `DataSaver<D>` (struct) — `new(filename, formatter, file_access)` resolves `filename` relative to
  the current directory, creates missing parent directories, opens the file and spawns a thread
  that writes the optional header and then one formatted line per item sent. `send(data)` panics
  if the thread has stopped. `Drop` closes the channel and joins the thread, printing any error to
  stderr instead of returning it.
- `FileAccess` (enum, `Deserialize` + `JsonSchema`, snake_case) — `Append` / `Create` (truncate).
  Part of the `cc_calculations` input schema.
- `Format<D>` (trait) — `header() -> Option<&str>` (defaults to `None`) and
  `format_data(&D) -> String`.
- `JsonFormat` (struct) — one `serde_json` line per item (JSON Lines). The only format in use.
- `DatFormat` (struct) — **unused.** Comma-separated `{:e}` values with a header line. Implemented
  for `Vec<D>`, `[D; N]` and `(D, Vec<D>)`.

### `src/potential_loader.rs`
- `PotentialLoader<P>` (struct) — **legacy, unused.** `Deserialize` holder of `points: Vec<P>` and
  `values: Vec<f64>`.

### `src/problem_selector.rs`
**Legacy, unused.** Replaced by `cc_problems::AvailableProblems` and `coupled_chan_cli`.
- `get_args()` (fn) — command-line arguments without the program name, as a `VecDeque<String>`.
- `ProblemMethod` (type) — `Box<dyn Fn(&mut VecDeque<String>) -> Result<()>>`.
- `ProblemSelector` (trait) — `NAME`, `list()`, and `select(args)`, which picks a problem by index
  from the arguments or stdin, or runs all of them for `-1`. Errors are printed, not returned.
- `problems_impl!` (macro, exported) — implements `ProblemSelector` from a `name => closure` list.

## Conventions and invariants

- Legacy items still compile and some have tests (`make_cache!`/`cache_function!`, `Params`,
  `ProblemSelector`), but nothing in the workspace uses them. Don't build new code on them.
  Removing them is the author's call.
- `HashVec::from_hashmap` takes its insertion order from `HashMap` iteration, so the index order
  of `vec` can differ from run to run. Order-dependent code built on `.vec` (e.g. summing operator
  terms in `cc_system`) is therefore not bit-reproducible.
- `DataSaver` output paths are relative to the process's current directory, not to the input file.
- Error handling is mixed: `anyhow` in `DataSaver::new` and `HashVec::modify`; panics in `send`,
  `JsonFormat` and `HashVec` indexing; write errors are only printed when the saver is dropped.
