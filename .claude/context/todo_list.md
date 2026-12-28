# Todo list

Index of possible logic/numerical errors, unsoundness, style issues and test gaps found while
working on the code. Missing documentation is not tracked here (for now).

Each issue has an ID and a few words here; the full description (anchors, failing case,
measurements, commit found) is one line in `todo_details.md`, looked up by ID (Grep
`^- PROP-4:`). Read this index whole; read only the detail lines you need.

- Index line: `- <ID> **<crate>** — <a few words>`; add "(possible)" when unconfirmed.
- IDs are `<PREFIX>-<n>`, numbered per prefix and never reused. Prefixes: ATOM atomic_systems,
  CALC cc_calculations, CC coupled_chan, CLI coupled_chan_cli, DRV cc_derive, HS hilbert_space,
  MATH cc_math_utils, MATU cc_matrix_utils, PRB cc_problems, PROP cc_propagator, PY coupled_chan_py,
  SCH single_chan, SPIN spin_algebra, UNIT unit_systems, WS workspace / several
  crates.
- Adding: next free number of the prefix, an index line here and a detail line there.
  Fixing: remove both lines and mention the ID in the change summary.

## Logic / numerical / soundness

- MATU-1 **cc_matrix_utils** — unpivoted LDLᵀ on indefinite matrices (possible)
- MATU-4 **cc_matrix_utils** — `diagonalize` panics on an empty matrix
- CC-1 **coupled_chan** — size-0 coupling makes a 0×0 `W` (possible)
- PROP-3 **cc_propagator** — constant-reference node count wrong for steps over `λ/2` (possible, unrealistic steps)
- PROP-4 **cc_propagator** — multi Numerov LDLᵀ drops asymmetry of `R` (possible)
- PROP-8 **cc_propagator** — Airy curvature error: channel averages, no long-step forms
- PROP-9 **cc_propagator** — Numerov has no guard for `f ≤ 0` (possible)
- PROP-17 **cc_propagator** — Airy step from the previous step's derivatives overshoots local features
- PROP-18 **cc_propagator** — inward propagation from `psi = 0` counts the start as a node
- CC-2 **coupled_chan** — `asymptote_dep` is `todo!()` for `Composite`, `Diagonal`
- CALC-5 **cc_calculations** — integer `num_linspace` runs past `end` when `|end - start| < n - 1`
- CALC-13 **cc_calculations** — `refine_resonance` samples at the fitted pole; a NaN fit counts as converged
- CALC-15 **cc_calculations** — `refine_resonance` rejects broad resonances: fixed ±50·`err` window around the bound-state crossing
- MATH-4 **cc_math_utils** — `brent_root_method` needs > 30 iterations on a kinked root function (possible)
- CC-5 **coupled_chan** — without channel names (rotor + atom) sign and degenerate mixing of asymptotic eigenvectors not fixed: saved `S` unusable for differential cross sections
- PY-1 **coupled_chan_py** — cross sections without channel names (rotor + atom) silently lack the weight `2N + 1`

## Style / structure

- WS-1 **workspace** — error-handling policy awaits decision
- UNIT-1 **unit_systems** — make standalone: move `JsonSchema` impl out of `atomic_units`
- WS-2 **atomic_systems, cc_calculations** — input units via panicking `scalar_value`
- MATH-1 **cc_math_utils** — `interpolations` gated behind unused feature `faer`
- MATH-2 **cc_math_utils** — `test_airy` clippy `excessive_precision`
- MATH-3 **cc_math_utils** — `RootError` `Display` ends with a newline
- UNIT-3 **coupled_chan_py** — `reduced_planck` truncated, units differ from Rust by 1.8e-9
- UNIT-2 **unit_systems** — `UNITS_CONVERTER` `RwLock` never written (possible)
- MATU-2 **cc_matrix_utils** — failed factorisations panic instead of `Result`
- MATU-3 **cc_matrix_utils** — backend traits and `nalgebra`/`ndarray` modules unused
- SPIN-1 **spin_algebra** — `From<Spin> for Angular` panics
- SPIN-2 **spin_algebra** — Wigner symbols slow in parallel scans (one global lock)
- CC-4 **coupled_chan** — `transform` duplicates `hilbert_space`
- ATOM-3 **atomic_systems** — `LenardJones` misspelling
- ATOM-4 **atomic_systems** — `Spline` scaling assert messages swapped
- CALC-8 **cc_calculations** — resonances dependant only for `System` changes (by design), `energy` registered needlessly
- CLI-1 **coupled_chan_cli** — panicking `parse_input`, unused items
- CALC-18 **cc_calculations** — `RegularSolutionInit` allocates an `N×N` matrix per step
- CALC-19 **cc_calculations** — `regular_solutions` duplicates `TwoSegmentPropagator::propagate_to`
- CALC-20 **cc_calculations** — reactive scattering small style issues (wrapper, fmt, dead code)
- CALC-24 **cc_calculations** — `Calc` cannot be usefully implemented outside the crate: `TypedProblemInput` has no public access
- CALC-25 **cc_calculations** — `entrance` given as a non-integer number gets only the generic `oneOf` message
- CALC-26 **cc_calculations** — rows of `s_0_matrix` arbitrary for degenerate states at `r_min` (e.g. spectator spins)
- PRB-3 **cc_problems** — reusable graph-problem helpers live in the application crate `cc_problems::common`

## Test coverage

- SCH-1 **single_chan** — MLR higher `betas` / damping untested
- PROP-15 **cc_propagator** — no independent reference for `r`-dependent coupling in multi-channel tests
- CALC-14 **cc_calculations** — graph `ResonancesCalc` untested (toy has no `r`-dependent potential)
