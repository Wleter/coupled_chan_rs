<!-- synced: ee97779 -->
# coupled_chan_cli

Command-line front end (`clap`): reads a problem input file (JSON/JSONC/JSON5/TOML, with optional
`defaults` files merged underneath), converts it to `ProblemInput` and runs it through
`cc_problems::available_problems()`. Also lists problems and writes a problem's JSON schema.

**Depends on (internal):** `cc_problems`, `cc_calculations` (`ProblemInput`); `coupled_chan`,
`cc_qol_utils` declared but unused (WS-3) · **Used by:** — (binary).

External: `clap`, `serde_json`, `json_comments`, `json5`, `toml`, `anyhow`; `clebsch-gordan`
declared but unused.

## Files

### `src/main.rs`
- `main` — `CoupledChanCli::parse().execute(available_problems())`.

### `src/lib.rs`
- `CoupledChanCli` — subcommands `problem`, `available-problems`, `scheme`; `execute(problems)`.

### `src/problem.rs`
- `ProblemArgs { input, plugin, workers, worker }` — `run_problems` (CLI-1).
- `parse_input(path)` — parses by file extension (CLI-1).
- `parse_input_defaults` (private) — merges `defaults` files (relative to the input) under the input.
- `into_problem_input(value, worker, workers)` — via private `ProgramInput`.

### `src/scheme.rs`
- `SchemeArgs { problem_name, save_path }` — `generate_scheme` writes the pretty JSON schema.

## Conventions and invariants

- Input top-level keys: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, optional `defaults`; later defaults override earlier ones, the input
  overrides all.
- Distributed runs: same input with `-W N -w i` for `i in 0..N`; the grid is split by index
  modulo `N` in `cc_calculations::DependenceCalc`.
