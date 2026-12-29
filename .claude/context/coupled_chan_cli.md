<!-- synced: 931dd3b -->
# coupled_chan_cli

Command-line front end (`clap`): reads a problem input file (JSON/JSONC/JSON5/TOML, with optional
`defaults` files merged underneath), converts it to `ProblemInput` and runs it through
`available_problems()`. Also lists problems and writes a problem's JSON schema.

**Depends on (internal):** `cc_calculations` (`ProblemInput`, `AvailableProblems`), `hilbert_space` (its `faer`),
the problem crates (optional, see "Features"); dev: `cc_dataset`, `cc_math_utils`, `unit_systems` · **Used by:** `example_problem` (library, without default features).

External: `clap`, `serde_json`, `json_comments`, `json5`, `toml`, `anyhow`; `faer` through
`hilbert_space`.

## Features

One per problem, named like its crate (`diatom_in_b_field`, `molecule_shielding`, `rotor_atom_in_b_field`, `single_channel_problem`),
all in `default`. Without them the registry is empty and no problem crate is a dependency, which is what a program with its own
problems uses.

## Files

### `src/main.rs`
- `main` — `CoupledChanCli::parse().execute(available_problems())`.

### `src/lib.rs`
- `available_problems()` — `AvailableProblems` with the problems of the enabled features.
- `CoupledChanCli` — subcommands `problem`, `available-problems`, `scheme`; `execute(problems)`,
  which sets faer's global parallelism to `Seq` (other programs using the crates have to do it
  themselves).

### `src/problem.rs`
- `ProblemArgs { input, workers, worker, replace }` — `run_problems`.
- `load_input(path)` — the input merged over its `defaults`, recursively (`load_nested`, private: paths relative to the listing file, error for a cycle).
- `parse_input(path)` — parses one file by its extension, without `defaults`.
- `merge` (private) — key by key; does not know enums (CLI-4).
- `into_problem_input(value, worker, workers, replace)` — drops `$schema`, adds the worker fields, rejects unknown keys.

### `src/scheme.rs`
- `SchemeArgs { problem_name, save_path }` — `generate_scheme` writes the pretty JSON schema.

### `tests/li2.rs`, `tests/li2_inputs/`
- Needs the feature `diatom_in_b_field` (`required-features`); the shielding schema is checked only with `molecule_shielding`.
- Runs of the program on a few points of `example_inputs/2li6` (the test inputs list them as `defaults`): scattering
  lengths, bound states, resonances against converged values, levels against Breit-Rabi, workers against a single run,
  the tracked schemas of `example_inputs/schemes` (both problems) against the `scheme` command. ~1 s.

### `tests/defaults.rs`
- `load_input` on small files (order, nesting, shared and circular defaults, errors) and the fields of `into_problem_input`.

## Conventions and invariants

- `--replace` (`-r`) removes the older files of the dataset after a successful run; an error with `-W` > 1.
- Input top-level keys: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, optional `defaults` and `$schema`; others are an error. Later defaults override earlier ones, also with
  the values from their own `defaults`; the input overrides all.
- Distributed runs: same input with `-W N -w i` for `i in 0..N`; the grid is split by index
  modulo `N` in `cc_calculations::DependenceCalc`.
