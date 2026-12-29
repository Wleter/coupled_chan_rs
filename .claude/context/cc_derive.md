<!-- synced: 1123b72 -->
# cc_derive

Proc-macro crate providing `#[derive(Parameters)]` (graph input handles for `cc_system::Parameters`) and
`#[derive(Record)]` (columns of a dataset, `cc_calculations::Record`).

**Depends on (internal):** none (generated code refers to `cc_system` or `cc_calculations`, directly or through `coupled_chan_rs`) · **Used by:**
`cc_calculations` (re-exports `Record`), `cc_system` (re-exports `Parameters`), and through it `atomic_systems`, `cc_calculations`,
`problems/*` (through `coupled_chan_rs`).

## Files

### `src/lib.rs`
- `derive_parameters` (proc-macro derive, attribute `parameter`) — generates `NameInputs` (same visibility, `Clone, Copy, Debug`) and `impl Parameters for Name`; rejects generic structs.
- `derive_record` (attribute `record`: `quantity = <expr>`, `flatten`; generic structs allowed), private `record_column`
  → `RecordColumn`.
- `named_fields` (private fn) — named fields of a struct or an error naming the derive.
- `is_nested` (private fn) — `#[parameter(nested)]`; any other key is a compile error.
- `crate_path(name)` (private fn) — `::name` of the direct dependency (also for `FoundCrate::Itself`, relying on `extern crate self as name` in that crate, so doctests work), otherwise `::coupled_chan_rs::name` (`FACADE`); follows renamed dependencies; an error naming both crates if neither is found.

## Conventions and invariants

- Only structs with named fields are supported.
- Plain fields become `Input<T>` via `builder.input(self.field)` (spanned at the field type, so a
  missing `PartialEq`/`Send`/`Sync` bound points at the field); nested fields call
  `Parameters::add_inputs`. Fields are moved out of `self` one by one, so the struct must not
  implement `Drop`.
