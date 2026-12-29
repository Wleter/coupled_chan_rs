<!-- synced: 5a1c45d -->
# coupled_chan_rs

Facade for crates outside the workspace that define problems: re-exports the library crates, so that one
dependency is enough. No items of its own.

**Depends on (internal):** `atomic_systems`, `cc_calculations`, `cc_system`, `coupled_chan`, `hilbert_space`,
`spin_algebra`, `unit_systems` · **Used by:** — (crates outside the workspace; `cc_derive` generates paths into it).

## Files

### `src/lib.rs`
- Re-exports the crates above as modules of the same names. The crate docs have a minimal problem as a doctest.

### `src/prelude.rs`
- `prelude` — what nearly every `Problem` needs: `Inputs`, `ModifierRecipe`, `ModifierRegistry`, `Problem`,
  `ProblemInputs`; `GraphBuilder`, `HamiltonianBuilder`, `Parameters` (trait and derive), `System`, `derived!`,
  `structure_node`; `Scalar`.

## Conventions and invariants

- Other internal crates are reached through these: `cc_propagator`, `single_chan` in `coupled_chan`, `cc_dataset` in
  `cc_calculations::record`, `faer` in `hilbert_space`.
- Without concrete problems (`cc_problems`) and the CLI (`coupled_chan_cli`), which a program adds itself. `serde` and
  `schemars` are not re-exported: their derives need them as direct dependencies.
- Modules must keep the names of the crates, `cc_derive::crate_path` relies on it. Tests and doctests here do not cover that
  fallback, as `cc_system` and `cc_calculations` are direct dependencies of this crate.
- Workspace crates do not use the facade.
