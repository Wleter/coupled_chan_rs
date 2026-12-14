<!-- synced: b4dcc23 -->
# Workspace overview

Rust workspace for solving the coupled-channel Schrödinger equation for atomic and molecular
collisions: scattering (S-matrix), bound states, adiabats and resonances. A physical system is
built from a basis and operators (`hilbert_space`, `spin_algebra`, `atomic_systems`), wrapped in a
parametrised `System` (`cc_system`), propagated radially (`cc_propagator`, `single_chan`,
`coupled_chan`), and driven by calculations defined in `cc_calculations`. Concrete problems are
registered in `cc_problems` and run from JSON/TOML input through `coupled_chan_cli`.

Edition 2024, resolver 3. Formatting requires nightly rustfmt (`cargo +nightly fmt --all`);
`max_width = 125`, `comment_width = 100`, vertical one-per-line imports.

## Crates

| Crate | Path | Purpose |
|-------|------|---------|
| cc_math_utils | crates/cc_math_utils | Special functions (Riccati–Bessel, Airy, Legendre), grids, Brent root finding, approx-eq test macros. |
| cc_matrix_utils | crates/cc_matrix_utils | Allocation-free faer routines (LDLᵀ/LBLᵀ/LU inverse with node counting, symmetric EVD, scratch buffers) plus minimal backend traits (`MatrixLike`, `MatrixCreation`) with faer/nalgebra/ndarray impls. |
| cc_qol_utils | crates/cc_qol_utils | Generic helpers: `Composite`/`Pair` containers, insertion-indexed `HashVec`, `CloneAny` trait objects, threaded `DataSaver` (JSON Lines). Also legacy unused parts (problem selector, caching macros, `Params`, potential loader). |
| cc_derive | crates/cc_derive | Proc-macro `#[derive(Parameters)]` generating `<Name>Ids` and a `cc_system::parameters::Parameters` impl (`#[parameter(nested)]` for nested structs). |
| unit_systems | crates/unit_systems | Dimensioned physical quantities and unit-system conversion tables; atomic units behind `au`. |
| hilbert_space | crates/hilbert_space | Typed product bases (`SpaceBasis`, `BasisId<T>`, filtering) and operator construction from matrix elements on acting subspaces (`operator_mel!`); generic over matrix backend, faer in practice. |
| spin_algebra | crates/spin_algebra | Spin/angular-momentum state types, coupled-basis builders, and spin operators / Wigner–Eckart and 6j/9j recoupling factors for matrix elements; re-exports `clebsch-gordan`. |
| cc_propagator | crates/cc_propagator | Propagator traits (`Propagator`, `Repr`: `Ratio`/`LogDeriv`, `Boundary`, `Solution`), step strategies, node counting and connection watchers; single-channel and allocation-free multi-channel (faer) Numerov, log-derivative (Johnson, Manolopoulos, quasi-adiabatic) and Airy propagators. |
| single_chan | crates/single_chan | Single-channel interactions (dispersion, function-based, interpolated, Morse/long-range, scaled) and S-matrix; re-exports single-channel propagators. |
| coupled_chan | crates/coupled_chan | Multi-channel couplings (composite, diagonal, masked, pair), S-matrix, basis transforms; re-exports `cc_propagator` and `single_chan` interactions. |
| cc_system | crates/cc_system | `System`: parameter registry + Hamiltonian spec (operator/potential specs) producing the coupling and angular blocks; parameter modifications. |
| atomic_systems | crates/atomic_systems | Atom, diatom, rotor–atom and TRAM bases, their operators and matrix elements, PEC/PES interactions. |
| cc_calculations | crates/cc_calculations | `Problem`/`DynProblem` traits with schema-validated input, and calculations: scattering, bound states, levels, adiabats, resonances, parameter dependence grids, Hamiltonian terms, potential scalings. |
| cc_problems | crates/cc_problems | Concrete problems (diatom in B field, rotor–atom in B field, single channel) and the `AvailableProblems` registry; re-exports the core crates. |
| coupled_chan_cli | crates/coupled_chan_cli | clap CLI: run problems from input files (JSON/JSON5/TOML), list problems, print input JSON schema. |
| benches | benches | `diol` benchmarks of operator creation (`hilbert_space`, `spin_algebra`). |

`coupled_chan_py/` is a Python package for analysing results (numpy/pandas); it is not part of the
Cargo workspace.

## Dependency layers

Bottom-up; internal dependencies only (dev-deps in parentheses).

1. **Foundations** (no internal deps): `cc_math_utils`, `cc_matrix_utils`, `cc_qol_utils`,
   `cc_derive`, `unit_systems` (dev: `cc_math_utils`).
2. **Algebra and propagation**: `hilbert_space` ← `cc_matrix_utils`;
   `cc_propagator` ← `cc_math_utils`, `cc_matrix_utils` (only with `multi_channel`).
3. `spin_algebra` ← `hilbert_space`;
   `single_chan` ← `cc_propagator[single_channel]`, `cc_math_utils`, `cc_qol_utils`.
4. `coupled_chan` ← `cc_propagator[multi_channel]`, `single_chan`, `cc_matrix_utils[faer]`,
   `cc_math_utils`, `cc_qol_utils`.
5. `cc_system` ← `coupled_chan`, `hilbert_space[faer]`, `spin_algebra`, `cc_derive`, `cc_qol_utils`.
6. `atomic_systems` ← `cc_system`, `coupled_chan`, `hilbert_space[faer]`, `spin_algebra`,
   `unit_systems`, `cc_qol_utils` (dev: `cc_math_utils`).
7. `cc_calculations` ← `atomic_systems`, `cc_system`, `coupled_chan`, `hilbert_space[faer]`,
   `spin_algebra`, `unit_systems`, `cc_math_utils`, `cc_qol_utils`.
8. **Applications**: `cc_problems` ← everything above; `coupled_chan_cli` ← `cc_problems`,
   `cc_calculations`, `coupled_chan`, `cc_qol_utils`.

## Cross-cutting conventions

- Linear algebra: `faer` is the backend used in practice (`coupled_chan::multi_channel::Matrix`,
  `cc_matrix_utils::faer`); nalgebra/ndarray support behind features in
  `cc_matrix_utils`/`hilbert_space` covers matrix construction only and is never enabled. The plan
  is to select the backend through traits. This is blocked because inversion and diagonalisation
  in propagator loops must not allocate, and only faer's low-level API (preallocated `MemBuffer`
  scratch) supports that. See `cc_matrix_utils.md`.
- Units: `unit_systems` is a workspace dependency with `au`, `serde`, `schemars` enabled.
- Errors: `anyhow` in application-level crates; small typed errors in foundations
  (e.g. `cc_math_utils::RootError`, `unit_systems::UnitError` via `thiserror`, a workspace dependency). Overall handling is inconsistent — see "Error handling policy".
- Input: problems/calculations deserialize with `serde` and publish JSON schemas via `schemars`
  (`deny_unknown_fields` is common); `cc_calculations` validates input against the schema.
- Tests: `#[cfg(test)] mod tests` in the same file; floating-point checks with
  `cc_math_utils::assert_approx_eq!`.
- Build: `.cargo/config.toml` sets `-C target-cpu=native`; `faer` is built at `opt-level = 3` in dev.
- External git dependencies: `clebsch-gordan` and `spline-interpolation` (author's own repos).

## Error handling policy (proposed, not yet decided)

Current state: inconsistent across the workspace. Panicking on wrong state is often intentional —
in a numerical calculation, continuing with invalid data is worse than stopping. But some crates
panic where an error would be appropriate, notably `unit_systems` on malformed unit strings.

Design intent: foundation crates (`cc_math_utils`, `cc_matrix_utils`, `unit_systems`,
`hilbert_space`, `spin_algebra`, `cc_propagator`) should be usable as standalone libraries, not
shaped around `coupled_chan_cli`. `unit_systems` currently isn't (CLI-oriented `schemars` impl
and global converter inside `atomic_units`, panicking parsing).

Proposed rules, to be confirmed by the author:
1. **Panic** for programmer errors and broken invariants: violated preconditions of an API,
   dimension/shape mismatches, impossible internal states. Document each with `# Panics`
   (like `std` slice indexing).
2. **Return `Result`** where the failure is caused by data from outside the program: parsing
   input/config, unit strings, files, schema validation. The error must say what in the input
   was wrong.
3. **Return `Result`/`Option`** for numerical outcomes a caller may reasonably handle:
   non-convergence, root not bracketed, no bound state in range. Important for parameter sweeps
   run in parallel, where one panic aborts the whole run instead of skipping one grid point.
4. Foundation crates use small typed errors (`enum` + `Display` + `Error`); they may also offer
   panicking convenience wrappers where that's ergonomic. Application crates
   (`cc_calculations`, `cc_problems`, `coupled_chan_cli`) use `anyhow` with `.context(...)`.

Until confirmed, treat these as guidance for reviews: report deviations as style/structure
issues, not bugs.

## Per-crate context status

| Crate | File |
|-------|------|
| cc_math_utils | `cc_math_utils.md` |
| unit_systems | `unit_systems.md` |
| cc_matrix_utils | `cc_matrix_utils.md` |
| cc_qol_utils | `cc_qol_utils.md` |
| hilbert_space | `hilbert_space.md` |
| spin_algebra | `spin_algebra.md` |
| cc_propagator | `cc_propagator.md` |
| cc_derive | `cc_derive.md` |
| single_chan | `single_chan.md` |
| coupled_chan | `coupled_chan.md` |
| cc_system | `cc_system.md` |
| atomic_systems | `atomic_systems.md` |
| cc_calculations | `cc_calculations.md` |
| cc_problems | `cc_problems.md` |
| coupled_chan_cli | `coupled_chan_cli.md` |
| benches | `benches.md` |
