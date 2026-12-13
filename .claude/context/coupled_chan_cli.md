<!-- synced: ee97779 -->
# coupled_chan_cli

Command-line front end (`clap`): reads a problem input file (JSON/JSONC/JSON5/TOML, with optional
`defaults` files merged underneath), converts it to `ProblemInput` and runs it through
`cc_problems::available_problems()`. Also lists problems and writes a problem's JSON schema.

**Depends on (internal):** `cc_problems` (`available_problems`, `AvailableProblems`),
`cc_calculations` (`ProblemInput`); `coupled_chan`, `cc_qol_utils` declared but unused ·
**Used by:** — (binary).

External: `clap`, `serde_json`, `json_comments`, `json5`, `toml`, `anyhow`; `clebsch-gordan`
declared but unused.

## Files

### `src/main.rs`
- `main` — `CoupledChanCli::parse().execute(available_problems())`.

### `src/lib.rs`
- `CoupledChanCli` — subcommands `problem` (`ProblemArgs`), `available-problems`, `scheme`
  (`SchemeArgs`); `parse()`, `execute(problems)`.

### `src/problem.rs`
- `ProblemArgs { input, plugin (unused), workers (-W, default 1), worker (-w, default 0) }` —
  `run_problems`.
- `parse_input(path) -> Value` — by extension; panics on read/parse errors or an unknown
  extension.
- `parse_input_defaults` (private) — `"defaults": path | [paths]` (relative to the input file);
  later defaults override earlier ones, the input overrides all (recursive object merge via
  `merge`/`merge_inplace`).
- `into_problem_input(value, worker, workers)` — via private `ProgramInput`.

### `src/scheme.rs`
- `SchemeArgs { problem_name (-p), save_path (-s) }` — `generate_scheme` writes the pretty JSON
  schema relative to the current directory.

## Conventions and invariants

- Input top-level keys: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, optional `defaults`.
- Distributed runs: launch the same input with `-W N -w i` for `i in 0..N`; the grid is split by
  index modulo `N` in `cc_calculations::DependenceCalc`.
