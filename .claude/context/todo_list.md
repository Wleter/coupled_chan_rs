# Todo list

Index of possible logic/numerical errors, unsoundness, style issues and test gaps found while
working on the code. Missing documentation is not tracked here (for now).

Each issue has an ID and a few words here; the full description (anchors, failing case,
measurements, commit found) is one line in `todo_details.md`, looked up by ID (Grep
`^- PROP-4:`). Read this index whole; read only the detail lines you need.

- Index line: `- <ID> **<crate>** — <a few words>`; add "(possible)" when unconfirmed.
- IDs are `<PREFIX>-<n>`, numbered per prefix and never reused. Prefixes: ATOM atomic_systems,
  CALC cc_calculations, CC coupled_chan, CLI coupled_chan_cli, DRV cc_derive, HS hilbert_space,
  MATH cc_math_utils, MATU cc_matrix_utils, PRB cc_problems, PROP cc_propagator, QOL
  cc_qol_utils, SCH single_chan, SPIN spin_algebra, UNIT unit_systems, WS workspace / several
  crates.
- Adding: next free number of the prefix, an index line here and a detail line there.
  Fixing: remove both lines and mention the ID in the change summary.

## Logic / numerical / soundness

- MATU-1 **cc_matrix_utils** — unpivoted LDLᵀ on indefinite matrices (possible)
- MATU-4 **cc_matrix_utils** — `diagonalize` panics on an empty matrix
- QOL-1 **cc_qol_utils** — `HashVec::extend_sep` wrong start index
- QOL-2 **cc_qol_utils** — `HashVec::from_hashmap` order is random per run (possible)
- QOL-3 **cc_qol_utils** — `DataSaver` writer-thread failure gives opaque panic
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
- CALC-16 **cc_calculations** — reactive scattering: no flux-conservation check; connection product may lose precision (possible)
- CALC-17 **cc_calculations** — reactive cross sections lack the identical-particle factor (possible)
- CALC-21 **cc_calculations** — reactive `inelastic_cross_sect` counts `l`-changing collisions within the entrance state as inelastic
- CC-5 **coupled_chan** — sign and degenerate mixing of asymptotic eigenvectors not fixed: saved `S` unusable for differential cross sections
- QOL-9 **cc_qol_utils** — several processes appending to one file corrupt `DataSaver` output

## Style / structure

- WS-1 **workspace** — error-handling policy awaits decision
- UNIT-1 **unit_systems** — make standalone: move `JsonSchema` impl out of `atomic_units`
- WS-2 **atomic_systems, cc_calculations** — input units via panicking `scalar_value`
- MATH-1 **cc_math_utils** — `interpolations` gated behind unused feature `faer`
- MATH-2 **cc_math_utils** — `test_airy` clippy `excessive_precision`
- MATH-3 **cc_math_utils** — `RootError` `Display` ends with a newline
- UNIT-2 **unit_systems** — `UNITS_CONVERTER` `RwLock` never written (possible)
- MATU-2 **cc_matrix_utils** — failed factorisations panic instead of `Result`
- MATU-3 **cc_matrix_utils** — backend traits and `nalgebra`/`ndarray` modules unused
- QOL-4 **cc_qol_utils** — legacy unused public items
- QOL-5 **cc_qol_utils** — `HashVec` fields are `pub`
- QOL-6 **cc_qol_utils** — `HashVec` impl bounds too strict, double `into_iter`
- QOL-7 **cc_qol_utils** — `DataSaver` small style issues
- QOL-8 **cc_qol_utils** — `DatFormat` impls duplicate a loop
- SPIN-1 **spin_algebra** — `From<Spin> for Angular` panics
- CC-3 **coupled_chan** — `SMatrix::from_log_deriv`/`from_ratio` duplicate
- CC-4 **coupled_chan** — `transform` duplicates `hilbert_space`
- ATOM-3 **atomic_systems** — `LenardJones` misspelling
- ATOM-4 **atomic_systems** — `Spline` scaling assert messages swapped
- CALC-8 **cc_calculations** — resonances dependant only for `System` changes (by design), `energy` registered needlessly
- CALC-9 **cc_calculations** — `ParallelExecutor::par_execute` swallows per-point errors
- CLI-1 **coupled_chan_cli** — panicking `parse_input`, unused items
- CALC-18 **cc_calculations** — `RegularSolutionInit` allocates an `N×N` matrix per step
- CALC-19 **cc_calculations** — reactive scattering duplicates `TwoSegmentPropagator::propagate_to` and `SMatrix::from_log_deriv`
- CALC-20 **cc_calculations** — reactive scattering small style issues (wrapper, `Default`, fmt, dead code)
- PRB-3 **cc_problems** — reusable graph-problem helpers live in the application crate `cc_problems::common`

## Test coverage

- SCH-1 **single_chan** — MLR higher `betas` / damping untested
- PROP-15 **cc_propagator** — no independent reference for `r`-dependent coupling in multi-channel tests
- CALC-14 **cc_calculations** — graph `ResonancesCalc` untested (toy has no `r`-dependent potential)
