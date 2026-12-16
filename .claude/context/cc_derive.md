<!-- synced: ee97779 -->
# cc_derive

Proc-macro crate providing `#[derive(Parameters)]`, which turns a struct of parameters into typed
ids and a type-erased registry for `cc_system::parameters`. Entry point: `derive_parameters`.

**Depends on (internal):** none (generated code refers to `cc_system`) · **Used by:**
`cc_system` (re-exports `Parameters`), and through it `cc_problems`.

## Files

### `src/lib.rs`
- `derive_parameters` (proc-macro derive, attribute `parameter`) — generates `NameIds` and `impl Parameters for Name`.
- `is_nested` (private fn) — detects `#[parameter(nested)]` (DRV-1).
- `cc_problems_path` (private fn) — resolves the `cc_system` crate path via `proc-macro-crate` (DRV-1).

## Conventions and invariants

- Only structs with named fields are supported.
- `#[parameter(nested)]` fields contribute `<T as Parameters>::Ids` and `PARAM_COUNT`
  consecutive ids; plain fields become `TypedParamId<T>` and must be `CloneAny`.
- Id order = field order, depth-first through nested structs; `registry()` must produce values
  in the same order, so the two loops in the expansion are kept in lockstep.
