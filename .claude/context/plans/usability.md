# Usability pitfalls

Obstacles to adding problems and calculations and to reading results, in this workspace or outside
of it, with possible improvements (survey at `f9d4f93`). Not plans yet: an item that is taken up
becomes a plan (`RM-<n>`) or a todo entry, and its row is removed once done. Sizes: S, M, L.

Suggested order: less boilerplate: P4 and P3; RM-6 on its own.

## Problem creation

Taken up by RM-14 (`problem_api.md`).

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| P3 | Repeated graph code: structure → basis → channels, and lists of curves × maskings (diatom, rotor–atom) | Helpers such as `radial_operator_term` and `radial_term_family(keys, operator, curve)` | M |
| P4 | Each scannable parameter needs a hand-written modifier, so most cannot be scanned (`a_hifi`, `dipole`, `rot_const`) | Modifiers from the derive, e.g. `#[parameter(scan)]`; only special ones by hand | M |

## Calculation creation

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| C2 | Scans can only write files, the grid loop is private | Public `scan` returning results in memory, for tests, optimisation and scripts | M |
| C5 | Inputs and modifiers of scattering and reactive scattering are duplicated and differ: only the reactive one scans `entrance` | A shared `CollisionInput` with one set of modifiers | S |
| C6 | Units are converted inside calculations, where bad compound units panic (WS-2) | Convert and check once, when the input is read | M |
| C7 | The toy system is `cfg(test)`, not usable in tests of external calculations | Expose it behind a feature `test-utils` | S |

## Reading results

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| R5 | Channels are numbered, not named: the CaF example switches `entrance` at a crossing by counting grid points | RM-6 | L |
| R6 | Results cannot be read back in Rust | A reader in `cc_dataset`, also useful for RM-8 | M |
