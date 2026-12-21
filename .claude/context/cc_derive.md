<!-- synced: ce775c9 -->
# cc_derive

Proc-macro crate providing `#[derive(Parameters)]`: graph input handles for
`cc_system::Parameters`. Entry point: `derive_parameters`.

**Depends on (internal):** none (generated code refers to `cc_system`) · **Used by:**
`cc_system` (re-exports the derive), and through it `atomic_systems`, `cc_calculations`,
`cc_problems`.

## Files

### `src/lib.rs`
- `derive_parameters` (proc-macro derive, attribute `parameter`) — generates `NameInputs` (same visibility, `Clone, Copy, Debug`) and `impl Parameters for Name`; rejects generic structs.
- `named_fields` (private fn) — named fields of a struct or an error naming the derive.
- `is_nested` (private fn) — `#[parameter(nested)]`; any other key is a compile error.
- `cc_system_path` (private fn) — `::cc_system` (also for `FoundCrate::Itself`, relying on `extern crate self as cc_system` in `cc_system`, so doctests work); missing crate is a compile error.

## Conventions and invariants

- Only structs with named fields are supported.
- Plain fields become `Input<T>` via `builder.input(self.field)` (spanned at the field type, so a
  missing `PartialEq`/`Send`/`Sync` bound points at the field); nested fields call
  `Parameters::add_inputs`. Fields are moved out of `self` one by one, so the struct must not
  implement `Drop`.
