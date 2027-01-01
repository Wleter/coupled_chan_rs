<!-- synced: 1123b72 -->
# Workspace overview

Rust workspace for solving the coupled-channel Schrödinger equation for atomic and molecular
collisions: scattering (S-matrix), bound states, adiabats and resonances. A physical system is
built from a basis and operators (`hilbert_space`, `spin_algebra`, `atomic_systems`), wrapped in a
parametrised `System` (`cc_system`), propagated radially (`cc_propagator`, `single_chan`,
`coupled_chan`), and driven by calculations defined in `cc_calculations`. Concrete problems are
crates of their own in `problems/`, run from JSON/TOML input through `coupled_chan_cli`.

Edition 2024, resolver 3. Formatting requires nightly rustfmt (`cargo +nightly fmt --all`);
`max_width = 125`, `comment_width = 100`, vertical one-per-line imports.

Per-crate maps are `<crate>.md` in this directory (`problems.md` for all of `problems/`).

**Reusability goal.** A new problem that needs a new basis should be doable in a small separate
project (by anyone, not only the author) that depends on the facade `coupled_chan_rs`. So everything a
problem commonly needs — bases and operators, graph/system building helpers, calculations,
modifier recipes — must be public and usable from outside the workspace, not hidden as
private helpers of a problem crate. For the same reason `coupled_chan_cli` has a library that
exposes the CLI, so a CLI for an external problem is easy to make. Keep this in mind when deciding
where a helper lives and what its visibility is.

## Crates

| Crate | Path | Purpose |
|-------|------|---------|
| cc_math_utils | crates/cc_math_utils | Special functions (Riccati–Bessel, Airy, Legendre), grids, Brent root finding, approx-eq test macros. |
| cc_matrix_utils | crates/cc_matrix_utils | Allocation-free faer routines (LDLᵀ/LBLᵀ/LU inverse with node counting, symmetric EVD, scratch buffers) plus minimal backend traits (`MatrixLike`, `MatrixCreation`) with faer/nalgebra/ndarray impls. |
| incremental_graph | crates/incremental_graph | Generic incremental computation: graph of input and derived nodes, recomputes only what changed. |
| cc_dataset | crates/cc_dataset | Datasets written by many processes: one Arrow IPC stream file with a header per writer. |
| cc_derive | crates/cc_derive | Proc-macro `#[derive(Parameters)]`: `<Name>Inputs` graph handles + `cc_system::Parameters` impl; `#[derive(Record)]`: `cc_calculations::Record` impl. |
| unit_systems | crates/unit_systems | Dimensioned physical quantities and unit-system conversion tables; atomic units behind `au`. |
| hilbert_space | crates/hilbert_space | Factor spaces with typed labels (`FactorSpace`, `FactorId<T>`), blocked bases selected from them, basis-independent operators from matrix elements on acting factors (`FactorOperator`, `factor_mel!`), new states as bases that can become factors (`FactorSpace::replaced`); faer-only. |
| spin_algebra | crates/spin_algebra | Spin/angular-momentum state types, coupled-basis builders, spin operators, Wigner–Eckart and 6j/9j recoupling factors; re-exports `clebsch-gordan`. |
| cc_propagator | crates/cc_propagator | Propagator traits (`Propagator`, `Repr`: `Ratio`/`LogDeriv`, `Boundary`, `Solution`), step strategies, node counting, watchers; single- and multi-channel (faer, allocation-free) Numerov, log-derivative and Airy propagators. |
| single_chan | crates/single_chan | Single-channel interactions (dispersion, function-based, interpolated, Morse/long-range, scaled), S-matrix and the bound-state search shared with `coupled_chan`; re-exports single-channel propagators. |
| coupled_chan | crates/coupled_chan | Multi-channel couplings (composite, diagonal, masked, pair), S-matrix, basis transforms; re-exports `cc_propagator` and `single_chan` interactions. |
| cc_system | crates/cc_system | `System` on an `incremental_graph` graph: parameters as inputs (`Parameters` derive), asymptotic terms (angular blocks) and radial terms (masked curves) as derived nodes, built with `HamiltonianBuilder` from operators, or `SystemBuilder` from matrices. |
| atomic_systems | crates/atomic_systems | Atom, diatom, rotor–atom and TRAM structures on `FactorSpace`, their coefficient-free operators, orbital recipes, PEC/PES interactions. |
| cc_calculations | crates/cc_calculations | `Problem`/`DynProblem` traits with schema-validated input, the `AvailableProblems` registry, and calculations: scattering, bound states, levels, adiabats, resonances, parameter dependence grids, Hamiltonian terms, potential scalings. |
| coupled_chan_cli | crates/coupled_chan_cli | clap CLI with a feature for each problem (`available_problems()`): run problems from input files (JSON/JSON5/TOML), list problems, print input JSON schema. |
| coupled_chan_rs | crates/coupled_chan_rs | Facade for problems outside the workspace: re-exports the library crates as modules, with a small `prelude`. |
| custom_problem, diatom_in_b_field, molecule_shielding, rotor_atom_in_b_field, single_channel_problem | problems/<crate> | Concrete problems, one crate each, all described in `problems.md`. |
| benches | benches | `diol` benchmarks of operator creation (`hilbert_space`, `spin_algebra`) and the propagators (`cc_propagator`). |

`coupled_chan_py/` is a Python package for analysing results (numpy/pandas/pyarrow/scipy; `cc_analysis.dataset` reads
the datasets: `partially_absorbing(dataset, loss_probability, phase)` (reactive scattering with `short_range_reflection`), `read(path) -> Dataset`, with `dataset[name]` as a stacked array, `data` (DataFrame), `parameters`, `results`, `input`, `units` (from the input), `skip_failed()`, `print_errors()`, `plot(y, x, by, unit)`, `cross_sections(g)` (adds the columns of `rates`); `cc_analysis.rates`:
cross sections (weights and `g` from the channel names, `m_degeneracy` and `g` override them, without names `g` is required), rate constants, sums over `M`, thermal averages; `cc_analysis.differential`: `differential_cross_sections(data, theta, names, g, incident)`; `cc_analysis.wave.WaveFunction(distances, wave_function)` (saved wave functions as quintic splines: call at `r`, `integrals(other, weight)` matrix over channels, `occupations`, `overlap(other, weight)`, `matrix_element(other, operator, weight)`, `expectation(operator, weight)`; 0 outside the saved distances; operators in the system basis, as the `matrices` of `hamiltonian terms`); tests in `coupled_chan_py/tests`, run there with
`../.venv/bin/python -m pytest`); not part of the
Cargo workspace.

`example_problem/` (workspace member) defines its own problem through the facade, for users to copy, see `coupled_chan_rs.md`.

`example_inputs/` (tracked inputs `2li6` with shared propagation files, `2CaF` shielding with a shared adiabats file, `2RbCs` microwave shielding, `custom` systems given by matrices, problem schemas) and `example_analysis/` (jupytext scripts reading `outputs/<script>/`, untracked data;
README on how to calculate them) are the examples; `inputs/`, `analysis/`, `data/` are the author's untracked files.

## Dependency layers

Bottom-up; internal dependencies only (dev-deps in parentheses).

1. **Foundations** (no internal deps): `cc_math_utils`, `cc_matrix_utils`,
   `cc_dataset`, `incremental_graph`, `cc_derive`, `unit_systems` (dev: `cc_math_utils`).
2. **Algebra and propagation**: `hilbert_space` ← `cc_matrix_utils[faer]`;
   `cc_propagator` ← `cc_math_utils`, `cc_matrix_utils` (only with `multi_channel`).
3. `spin_algebra` ← `hilbert_space`;
   `single_chan` ← `cc_propagator[single_channel]`, `cc_math_utils`.
4. `coupled_chan` ← `cc_propagator[multi_channel]`, `single_chan`, `cc_matrix_utils[faer]`,
   `cc_math_utils`.
5. `cc_system` ← `coupled_chan`, `hilbert_space`, `spin_algebra`, `incremental_graph`, `cc_derive`, `unit_systems`
   (dev: `cc_math_utils`).
6. `atomic_systems` ← `cc_system`, `coupled_chan`, `hilbert_space`, `spin_algebra`,
   `unit_systems` (dev: `cc_math_utils`).
7. `cc_calculations` ← `atomic_systems`, `cc_system`, `coupled_chan`, `hilbert_space`,
   `unit_systems`, `cc_math_utils` (tests only), `cc_dataset`, `cc_derive`.
8. **Facade**: `coupled_chan_rs` ← `atomic_systems`, `cc_calculations`, `cc_system`, `coupled_chan`, `hilbert_space`,
   `spin_algebra`, `unit_systems`; used by the problems and crates outside the workspace.
9. **Problems**: `custom_problem`, `diatom_in_b_field`, `molecule_shielding`, `rotor_atom_in_b_field`, `single_channel_problem` ← `coupled_chan_rs`
   (dev: `cc_math_utils`).
10. **Applications**: `coupled_chan_cli` ← `cc_calculations`, `hilbert_space`, the problems (optional, default features;
   dev: `cc_dataset`, `cc_math_utils`, `unit_systems`); `example_problem` ← `coupled_chan_rs`, `coupled_chan_cli` without default features.

## Cross-cutting conventions

- Linear algebra: `faer` is the backend in practice (`coupled_chan::multi_channel::Matrix`,
  `cc_matrix_utils::faer`, `hilbert_space` is faer-only); the nalgebra/ndarray trait impls in
  `cc_matrix_utils` have no users (MATU-3). A backend-agnostic matrix type is planned (RM-3); it is
  blocked because propagator loops must not allocate, which only faer's low-level API
  (preallocated `MemBuffer` scratch) supports. See `cc_matrix_utils.md`.
- Units: `unit_systems` is a workspace dependency with `au`, `serde`, `schemars` enabled.
- Errors: `anyhow` in application-level crates; small typed `thiserror` errors in foundations
  (e.g. `cc_math_utils::RootError`, `unit_systems::UnitError`). See "Error handling policy".
- Input: problems/calculations deserialize with `serde` and publish JSON schemas via `schemars`
  (`deny_unknown_fields` is common); `cc_calculations` validates input against the schema.
- Tests: `#[cfg(test)] mod tests` in the same file; floating-point checks with
  `cc_math_utils::assert_approx_eq!`.
- Build: `.cargo/config.toml` sets `-C target-cpu=native`; the whole dev profile is at
  `opt-level = 3`, because generic `faer` code is compiled at the opt-level of the crate
  instantiating it (unoptimised multi-channel propagation is ~30–70× slower).
- External git dependencies: `clebsch-gordan` and `spline-interpolation` (author's own repos).

## Error handling policy (proposed, not yet decided — WS-1)

Panicking on wrong state is often intentional: continuing a numerical calculation with invalid
data is worse than stopping. Current handling is inconsistent (e.g. `unit_systems` panics on
malformed unit strings).

Design intent: foundation crates (`cc_math_utils`, `cc_matrix_utils`, `unit_systems`,
`hilbert_space`, `spin_algebra`, `cc_propagator`) should be usable as standalone libraries, not
shaped around `coupled_chan_cli` (see UNIT-1, WS-2).

Proposed rules:
1. **Panic** for programmer errors and broken invariants (violated preconditions, shape
   mismatches, impossible states); document each with `# Panics`.
2. **Return `Result`** for failures caused by external data (input/config parsing, unit strings,
   files, schema validation); the error says what in the input was wrong.
3. **Return `Result`/`Option`** for numerical outcomes a caller may handle (non-convergence,
   root not bracketed, no bound state in range), so one grid point of a parallel sweep can be
   skipped instead of aborting the run.
4. Foundation crates use small typed errors (`enum` + `Display` + `Error`), optionally with
   panicking convenience wrappers; application crates (`cc_calculations`, the problems,
   `coupled_chan_cli`) use `anyhow` with `.context(...)`.

Until confirmed, report deviations in reviews as style/structure issues, not bugs.
