# Usability pitfalls

Obstacles to adding problems and calculations and to reading results, in this workspace or outside
of it, with possible improvements (survey at `f9d4f93`). Not plans yet: an item that is taken up
becomes a plan (`RM-<n>`) or a todo entry, and its row is removed once done. Sizes: S, M, L.

Suggested order: CALC-23 (a panic at one grid point aborts the scan); use from outside: P1, P2, C1, C3,
then P6 to prove it; less boilerplate: C4 with R1 and R2 (one metadata design), then P4 and P3; RM-6 on
its own.

## Problem creation

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| P1 | Helpers every problem needs (`operator_term`, `au_node`, `ScanProblem`, `scan_calculations`) are in the application crate `cc_problems` (PRB-3) | Move them to `cc_system`, `cc_calculations` and `atomic_systems` | S |
| P2 | External crates must match many crates and git dependencies | One facade crate with a `prelude`; it could also hold `AvailableProblems`, so the CLI library no longer needs `cc_problems` | S |
| P3 | Repeated graph code: structure → basis → channels, and lists of curves × maskings (diatom, rotor–atom) | Helpers such as `radial_operator_term` and `radial_term_family(keys, operator, curve)` | M |
| P4 | Each scannable parameter needs a hand-written modifier, so most cannot be scanned (`a_hifi`, `dipole`, `rot_const`) | Modifiers from the derive, e.g. `#[parameter(scan)]`; only special ones by hand | M |
| P5 | Every problem needs a struct, `Default`, `new` and a `calculations` field only to store the map | `Problem::calculations()` as an associated function | S |
| P6 | No template of an external problem | A small tested example crate with its own basis, `main.rs` and input | S |

## Calculation creation

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| C1 | `Calc` is public, but its input has only private fields (CALC-24) | Public accessors, or seal `Calc` and document `SingleCalc` as the extension point | S |
| C2 | Scans can only write files, the grid loop is private | Public `scan` returning results in memory, for tests, optimisation and scripts | M |
| C3 | `scan_calculations` is a fixed list, unclear how to add or drop a calculation | A builder, e.g. `Calculations::standard().with("my calc", …)` | S |
| C4 | `Record` has names and values of the columns in two lists that must match by order | `#[derive(Record)]` with complex numbers and matrices | M |
| C5 | Inputs and modifiers of scattering and reactive scattering are duplicated and differ: only the reactive one scans `entrance` | A shared `CollisionInput` with one set of modifiers | S |
| C6 | Units are converted inside calculations, where bad compound units panic (WS-2) | Convert and check once, when the input is read | M |
| C7 | The toy system is `cfg(test)`, not usable in tests of external calculations | Expose it behind a feature `test-utils` | S |

## Reading results

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| R1 | `cc_analysis.dataset` reshapes columns by hard-coded names (`wave_function`, `matrices`, `s_value`), so a new calculation needs changes in Python | Shape and complex type in the Arrow field metadata, decoded generically | M |
| R2 | Everything is in atomic units, converted by hand (`* Gauss`, `* GHz`) | Dimension of each column in the metadata; `read_dataset(path, units={"magnetic_field": "Gauss"})` | M |
| R3 | Column `parameter` can be a field or an energy | Save the name of the searched parameter | S |
| R4 | Only the inputs that differ between files are shown | `read_input(path)` with the full input and header | S |
| R5 | Channels are numbered, not named: the CaF example switches `entrance` at a crossing by counting grid points | RM-6 | L |
| R6 | Results cannot be read back in Rust | A reader in `cc_dataset`, also useful for RM-8 | M |
