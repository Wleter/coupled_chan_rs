<!-- synced: c40286d -->
# cc_derive

Proc-macro crate providing `#[derive(Parameters)]` (typed ids and a type-erased registry for
`cc_system::parameters`, old API) and `#[derive(GraphParameters)]` (graph input handles for
`cc_system::graph`, RM-1). Entry points: `derive_parameters`, `derive_graph_parameters`.

**Depends on (internal):** none (generated code refers to `cc_system`) · **Used by:**
`cc_system` (re-exports both derives), and through it `cc_problems`.

## Files

### `src/lib.rs`
- `derive_parameters` (proc-macro derive, attribute `parameter`) — generates `NameIds` and `impl Parameters for Name`.
- `derive_graph_parameters` (proc-macro derive, attribute `parameter`) — generates `NameInputs` (same visibility, `Clone, Copy, Debug`) and `impl GraphParameters for Name`; rejects generic structs.
- `named_fields` (private fn) — named fields of a struct or an error naming the derive; shared by both derives.
- `is_nested` (private fn) — `#[parameter(nested)]`; any other key is a compile error.
- `cc_system_path` (private fn) — `::cc_system` (also for `FoundCrate::Itself`, relying on `extern crate self as cc_system` in `cc_system`, so doctests work); missing crate is a compile error.

## Conventions and invariants

- Only structs with named fields are supported.
- `Parameters`: `#[parameter(nested)]` fields contribute `<T as Parameters>::Ids` and
  `PARAM_COUNT` consecutive ids; plain fields become `TypedParamId<T>` and must be `CloneAny`.
  Id order = field order, depth-first through nested structs; `registry()` must produce values
  in the same order, so the two loops in the expansion are kept in lockstep.
- `GraphParameters`: plain fields become `Input<T>` via `builder.input(self.field)` (spanned at
  the field type, so a missing `PartialEq`/`Send`/`Sync` bound points at the field); nested
  fields call `GraphParameters::add_inputs`. Fields are moved out of `self` one by one, so the
  struct must not implement `Drop`.
