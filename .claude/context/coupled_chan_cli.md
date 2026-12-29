<!-- synced: 49bd8f7 -->
# coupled_chan_cli

Command-line front end (`clap`): reads a problem input file (JSON/JSONC/JSON5/TOML, with optional
`defaults` files merged underneath), converts it to `ProblemInput` and runs it through
`cc_problems::available_problems()`. Also lists problems and writes a problem's JSON schema.

**Depends on (internal):** `cc_calculations` (`ProblemInput`, `AvailableProblems`), `hilbert_space` (its `faer`),
`cc_problems` (only `main.rs` and tests); dev: `cc_dataset`, `cc_math_utils` · **Used by:** — (binary).

External: `clap`, `serde`, `serde_json`, `json_comments`, `json5`, `toml`, `anyhow`; `faer` through
`hilbert_space`.

## Files

### `src/main.rs`
- `main` — `CoupledChanCli::parse().execute(available_problems())`.

### `src/lib.rs`
- `CoupledChanCli` — subcommands `problem`, `available-problems`, `scheme`; `execute(problems)`,
  which sets faer's global parallelism to `Seq` (other programs using the crates have to do it
  themselves).

### `src/problem.rs`
- `ProblemArgs { input, plugin, workers, worker, replace }` — `run_problems` (CLI-1).
- `parse_input(path)` — parses by file extension (CLI-1).
- `parse_input_defaults` (private) — merges `defaults` files (relative to the input) under the input.
- `into_problem_input(value, worker, workers, replace)` — via private `ProgramInput`.

### `src/scheme.rs`
- `SchemeArgs { problem_name, save_path }` — `generate_scheme` writes the pretty JSON schema.

### `tests/li2.rs`, `tests/li2_inputs/`
- Runs of the program on a few points of `example_inputs/2li6` (the test inputs list them as `defaults`): scattering
  lengths, bound states, resonances against converged values, levels against Breit-Rabi, workers against a single run,
  the tracked schemas of `example_inputs/schemes` (both problems) against the `scheme` command. ~1 s.

## Conventions and invariants

- `--replace` (`-r`) removes the older files of the dataset after a successful run; an error with `-W` > 1.
- Input top-level keys: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, optional `defaults`; later defaults override earlier ones, the input
  overrides all.
- Distributed runs: same input with `-W N -w i` for `i in 0..N`; the grid is split by index
  modulo `N` in `cc_calculations::DependenceCalc`.
