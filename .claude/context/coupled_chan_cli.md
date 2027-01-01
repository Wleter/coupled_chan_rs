<!-- synced: cca1719 -->
# coupled_chan_cli

Command-line front end (`clap`): reads a problem input file (JSON/JSONC/JSON5/TOML, with optional
`defaults` files merged underneath), converts it to `ProblemInput` and runs it through
`available_problems()`. Also lists problems and writes a problem's JSON schema.

**Depends on (internal):** `cc_calculations` (`ProblemInput`, `AvailableProblems`), `hilbert_space` (its `faer`),
the problem crates (optional, see "Features"); dev: `cc_dataset`, `cc_math_utils`, `unit_systems` · **Used by:** `example_problem` (library, without default features).

External: `clap`, `serde_json`, `json_comments`, `json5`, `toml`, `anyhow`; `faer` through
`hilbert_space`.

## Features

One per problem, named like its crate (`custom_problem` and `molecule_shielding` (two problems each), `diatom_in_b_field`, `rotor_atom_in_b_field`, `single_channel_problem`),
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
- `ProblemArgs { input, workers, worker, replace, resume }` — `run_problems`.
- `read_files(path)` — the file and its `defaults`, recursively, as a list in override order (`push_files`, private: paths relative to the listing file, error for a cycle).
- `parse_input(path)` — parses one file by its extension, without `defaults`.
- `into_problem_input(input, worker, workers, replace, resume)` — drops `$schema`, adds the worker fields, rejects unknown keys.

### `src/merge.rs`
- `merge_files(files, schema)` — merges in order, key by key; by the problem schema (`scheme_for`) another enum variant (tag `type` or single key) or another key of a `maxProperties: 1` object replaces the whole value. `calculation_parameters` use the schema of the last `calculation` and always merge.
- `Schemas` (private) — follows `$ref` (`cc_calculations::parameter_schema::definition_name`), `oneOf`/`anyOf`; relies on the `if`/`then` layout of `cc_calculations::problem::problem_schema`.

### `src/scheme.rs`
- `SchemeArgs { problem_name, save_path }` — `generate_scheme` writes the JSON schema with `format_json` (private; objects and arrays that fit in 125 characters on one line). It describes a whole input: fields that are only in `defaults` are reported as missing by editors, wanted by the author (2026-12-29) over a schema without required fields.

### `tests/li2.rs`, `tests/li2_inputs/`
- Needs the feature `diatom_in_b_field` (`required-features`); the shielding schema is checked only with `molecule_shielding`.
- Runs of the program on a few points of `example_inputs/2li6` (the test inputs list them as `defaults`): scattering
  lengths, bound states, resonances against converged values, levels against Breit-Rabi, workers against a single run,
  the tracked schemas of `example_inputs/schemes` against the `scheme` command; overriding by other enum variants. ~1 s.
- Module `custom`: problems of `custom_problem` with matrices of 6Li2 from `hamiltonian terms` against `diatom in B field`.

### `tests/defaults.rs`
- `read_files` with `merge_files` on small files (order, nesting, shared and circular defaults, errors) and the fields of `into_problem_input`.

## Conventions and invariants

- `--replace` (`-r`) removes the older files of the dataset after a successful run; an error with `-W` > 1.
- `--resume` skips the points with results from the same input, not together with `--replace`; also with workers.
- Input top-level keys: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, optional `defaults` and `$schema`; others are an error. Later defaults override earlier ones, each after its own `defaults`; the input overrides all.
- Distributed runs: same input with `-W N -w i` for `i in 0..N`; the grid is split by index
  modulo `N` in `cc_calculations::DependenceCalc`.
