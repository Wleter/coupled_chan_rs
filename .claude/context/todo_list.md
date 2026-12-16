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

- CALC-1 **cc_calculations** — `scalar_from_f64_inplace` zero branch is a no-op
- MATU-1 **cc_matrix_utils** — unpivoted LDLᵀ on indefinite matrices (possible)
- QOL-1 **cc_qol_utils** — `HashVec::extend_sep` wrong start index
- QOL-2 **cc_qol_utils** — `HashVec::from_hashmap` order is random per run (possible)
- QOL-3 **cc_qol_utils** — `DataSaver` writer-thread failure gives opaque panic
- PROP-1 **cc_propagator** — Airy series "inaccurate" warning never fires
- CC-1 **coupled_chan** — size-0 coupling makes a 0×0 `W` (possible)
- PROP-2 **cc_propagator** — imbedding round-off `~ε/h` per step limits accuracy
- PROP-3 **cc_propagator** — constant-reference node count wrong for steps over `λ/2` (possible)
- PROP-4 **cc_propagator** — multi Numerov LDLᵀ drops asymmetry of `R` (possible)
- PROP-5 **cc_propagator** — log-derivative NaN at `W = 0`; Airy imprecise there
- PROP-6 **cc_propagator** — Airy asymptotic branch used for large `|dx/x|`
- PROP-7 **cc_propagator** — `local_wavelength` ignores coupling (possible)
- PROP-8 **cc_propagator** — multi Airy error estimate dilutes `W''`, `k → 0` (possible)
- PROP-9 **cc_propagator** — Numerov has no guard for `f ≤ 0` (possible)
- PROP-17 **cc_propagator** — `propagate_to` can miss the target by rounding, extra ~1e-16 step
- CC-2 **coupled_chan** — `asymptote_dep` is `todo!()` for `Composite`, `Diagonal`
- ATOM-1 **atomic_systems** — `HalfI32Scheme` schema rejects negative values
- ATOM-2 **atomic_systems** — `dipole_dipole_tram_mel` wrong 3j for `N' ≠ N`
- CALC-2 **cc_calculations** — bound-state `boundaries.1` never used
- CALC-3 **cc_calculations** — `bisection_search` upper bracket off by one
- CALC-4 **cc_calculations** — dependence `sort_by` comparator not a total order
- CALC-5 **cc_calculations** — integer `num_linspace` misses `end`, wrong direction
- CALC-6 **cc_calculations** — `VanishingWkb` derivative uses `max(W, 0)` (possible)
- CALC-7 **cc_calculations** — setting a PEC scaling resets other types (possible)
- CALC-8 **cc_calculations** — resonances dependant ignores calc-input changes (possible)
- PRB-2 **cc_problems** — missing PES spin configuration panics on map indexing

## Style / structure

- WS-1 **workspace** — error-handling policy awaits decision
- UNIT-1 **unit_systems** — make standalone: move `JsonSchema` impl out of `atomic_units`
- WS-2 **atomic_systems, cc_calculations** — input units via panicking `scalar_value`
- MATH-1 **cc_math_utils** — `interpolations` gated behind unused feature `faer`
- MATH-2 **cc_math_utils** — `test_airy` clippy `excessive_precision`
- UNIT-2 **unit_systems** — `UNITS_CONVERTER` `RwLock` never written (possible)
- MATU-2 **cc_matrix_utils** — failed factorisations panic instead of `Result`
- MATU-3 **cc_matrix_utils** — `nalgebra`/`ndarray` modules untested
- QOL-4 **cc_qol_utils** — legacy unused public items
- WS-3 **cc_problems, coupled_chan_cli** — unused `cc_qol_utils` dependency
- QOL-5 **cc_qol_utils** — `HashVec` fields are `pub`
- QOL-6 **cc_qol_utils** — `HashVec` impl bounds too strict, double `into_iter`
- QOL-7 **cc_qol_utils** — `DataSaver` small style issues
- QOL-8 **cc_qol_utils** — `DatFormat` impls duplicate a loop
- HS-1 **hilbert_space** — `forget` before `push_subspace` gives id 0
- HS-2 **hilbert_space** — unused public items
- SPIN-1 **spin_algebra** — `From<Spin> for Angular` panics
- PROP-10 **cc_propagator** — duplication across propagators
- PROP-11 **cc_propagator** — Airy series allocate per call, `println!`
- PROP-12 **cc_propagator** — duplicated Airy constants, redundant `use std::f64`
- PROP-13 **cc_propagator** — unused / over-exposed items
- PROP-14 **cc_propagator** — stale Numerov comment, Airy `y1` scratch use
- CC-3 **coupled_chan** — `SMatrix::from_log_deriv`/`from_ratio` duplicate
- CC-4 **coupled_chan** — `transform` duplicates `hilbert_space`
- ATOM-3 **atomic_systems** — `LenardJones` misspelling
- DRV-1 **cc_derive** — wrong path helper, swallowed attribute errors
- ATOM-4 **atomic_systems** — `Spline` scaling assert messages swapped
- ATOM-5 **atomic_systems** — unused/duplicated operator code, naming
- CALC-9 **cc_calculations** — duplicated rebuild/search code, `println!`
- PRB-1 **cc_problems** — duplicates `cc_calculations` bound-state code
- CLI-1 **coupled_chan_cli** — panicking `parse_input`, unused items

## Test coverage

- SCH-1 **single_chan** — MLR higher `betas` / damping untested
- PROP-15 **cc_propagator** — no `r`-dependent coupling in multi-channel tests
- PROP-16 **cc_propagator** — accuracy table of all propagators vs analytic cases (tooling)
