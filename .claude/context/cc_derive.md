<!-- synced: ee97779 -->
# cc_derive

Proc-macro crate providing `#[derive(Parameters)]`, which turns a struct of parameters into typed
ids and a type-erased registry for `cc_system::parameters`. Entry point: `derive_parameters`.

**Depends on (internal):** none (generates code referring to `cc_system`) · **Used by:**
`cc_system` (re-exports `Parameters` from `lib.rs` and `parameters.rs`), and through it
`cc_problems` (problem parameter structs).

## Files

### `src/lib.rs`
- `derive_parameters` (`#[proc_macro_derive(Parameters, attributes(parameter))]`) — expands the
  derive; errors become `compile_error!`.
- For a struct `Name` with named fields it generates:
  - `pub struct NameIds` — one field per input field: `TypedParamId<T>` for plain fields,
    `<T as Parameters>::Ids` for fields marked `#[parameter(nested)]`.
  - `impl Parameters for Name` — `type Ids = NameIds`, `ids_at(offset)` (ids numbered in field
    order starting at `offset`; nested structs take `PARAM_COUNT` consecutive ids),
    `PARAM_COUNT` (sum over fields), `registry(&self)` (clones every plain field into a
    `ParameterRegistry`, extends with nested registries, same order as the ids).
- `is_nested` (private fn) — detects `#[parameter(nested)]`; other `parameter(...)` contents are
  ignored without error.
- `cc_problems_path` (private fn) — resolves the path of the `cc_system` crate via
  `proc-macro-crate` (`crate` inside `cc_system` itself); panics if it is not a dependency.

## Conventions and invariants

- Only structs with named fields are supported; enums, unions and tuple structs give a compile
  error.
- Id order = field order, depth-first through nested structs; `registry()` must produce values
  in the same order, so the two loops in the expansion are kept in lockstep.
- Plain fields must satisfy `cc_system::parameters` bounds (`CloneAny`), since `registry()` clones
  them into the registry.
