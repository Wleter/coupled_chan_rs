<!-- synced: aa129fd -->
# coupled_chan_rs

Facade for crates outside the workspace that define problems: re-exports the library crates, so that one
dependency is enough. No items of its own.

**Depends on (internal):** `atomic_systems`, `cc_calculations`, `cc_system`, `coupled_chan`, `hilbert_space`,
`spin_algebra`, `unit_systems` · **Used by:** the crates in `problems/`, `example_problem` (and crates outside the workspace; `cc_derive` generates paths into it).

## Files

### `src/lib.rs`
- Re-exports the crates above as modules of the same names. The crate docs have a minimal problem as a doctest and point to
  `SingleCalc` for new calculations.

### `src/prelude.rs`
- `prelude` — what nearly every `Problem` needs: `Inputs`, `ModifierRecipe`, `ModifierRegistry`, `Problem`,
  `ProblemInputs`, `Scan` (trait and derive), `ScanKind`; `GraphBuilder`, `HamiltonianBuilder`, `Parameters` (trait and derive), `System`, `derived!`,
  `structure_node`; `Interactions`; `Scalar` and all of `phys_quantities`.

### `tests/own_calc.rs`
- `Calc` implemented outside `cc_calculations`: reads its input, loops over points itself, writes a dataset with the header.

## Conventions and invariants

- Other internal crates are reached through these: `cc_propagator`, `single_chan` in `coupled_chan`, `cc_dataset` in
  `cc_calculations::record`, `faer` in `hilbert_space`.
- Without concrete problems (`problems/*`) and the CLI (`coupled_chan_cli`), which a program adds itself. `serde` and
  `schemars` are not re-exported: their derives need them as direct dependencies.
- Modules must keep the names of the crates, `cc_derive::crate_path` relies on it. Tests and doctests here do not cover that
  fallback, as `cc_system` and `cc_calculations` are direct dependencies of this crate.
- Library crates of the workspace do not use the facade; `problems/*` and `example_problem` do.

## `example_problem/` (top of the repo)

Workspace member for users to copy, with only `coupled_chan_rs` and `coupled_chan_cli` as library dependencies; like the crates in
`problems/` it checks that the derives work through the facade, so it must not depend on `cc_system` or `cc_calculations` directly. The README has the
build settings and git dependencies of a copy outside the workspace (as such built once by hand, not tested regularly).

- `coupled_chan_cli` without its default features, which are the problems of the repository.
- `src/problem.rs` — `FineStructureProblem` ("atom with fine structure"): `|L m_L⟩|S m_S⟩`, one `l`, terms `spin_orbit`, `zeeman_l`,
  `zeeman_s` (energy `+g B m`), isotropic `potential`; modifiers `magnetic_field` (all scans), `red_mass` (searches, scattering), `l` (basis), all from attributes. No channel names. `calculations`: the standard ones and `excitation scan`.
- `src/excitation.rs` — `ExcitationCalc`, a calculation of its own as an example of `SingleCalc`: energies relative to the state
  `reference` (index; missing → error in the row), modifiers `excitation_mods` (`reference`) and `levels_mods`.
- `input/` — `boron_helium` (defaults), `levels`, `excitation`, `scattering`; not named `inputs`, which the root `.gitignore` ignores.
- `tests/inputs.rs` — runs the inputs with the program; levels and excitation energies against 2×2 eigenvalues, scattering against the shift by the
  fine-structure splitting. Its dataset helpers are like those of `coupled_chan_cli/tests/li2.rs`, repeated so that the project is complete.
