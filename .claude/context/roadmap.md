# Roadmap

Index of planned work. Each plan has an ID and a few words here; a plan that has been designed
has its own file in `plans/` (decisions, open questions, subtasks with status). Read this index
whole; read a plan file only when working on it.

- Index line: `- <ID> **<crates>** — <a few words> — <status>[ — plans/<file>.md]`.
- IDs are `RM-<n>`, never reused. Status: `idea`, `designing`, `in progress (branch …)`, `done`.
- A plan is removed from the index once merged; its file goes with it.

## Plans

- RM-1 **incremental crate, hilbert_space, cc_system, cc_calculations, cc_problems** — Hamiltonian
  as an incremental graph: general bases (products, selections, transforms) and operators,
  recompute only what changed — in progress (branch `hamiltonian_refactor`) —
  plans/hamiltonian_graph.md
- RM-2 **hilbert_space** — continuous factors (e.g. `r`) represented on a DVR grid or another
  finite basis, so the radial coordinate can enter the same basis/operator model as the discrete
  factors — idea (after RM-1; fits the RM-1 model as a factor with dense operators)
- RM-3 **cc_matrix_utils, hilbert_space, coupled_chan, cc_propagator** — backend-agnostic matrix
  type, so the linear-algebra backend (faer now; nalgebra, ndarray, …) can be switched in one place
  instead of naming `faer::Mat` everywhere. Must cover the allocation-free in-place routines with
  preallocated scratch of the propagators (the blocker noted in `cc_matrix_utils.md`). Replaces the
  unused `MatrixLike`/`MatrixCreation` traits (MATU-3); `hilbert_space` is faer-only since RM-1
  6f-iv — idea
- RM-4 **atomic_systems, cc_problems** — spins in `molecule shielding`: the rotor spins `s`, `i_a`,
  `i_b` with their monomer terms (spin–rotation, hyperfine, Zeeman if a magnetic field is added)
  instead of spectators; the dressing then has to act on the rotation and spin factors together
  (only the total projection conserved), so `RotorRotation::dressing` and its `ñ` labelling by
  rank per `m_n` need a generalisation (see RM-6 for the labelling) — idea
- RM-5 **cc_propagator, cc_calculations, cc_problems** — reactive (absorbing) short-range boundary
  condition, e.g. a fully absorbing log-derivative at `r_min` for loss in shielding, instead of
  the classically forbidden start — in progress (branch `experimental`; calculation in
  `cc_calculations::calculations::reactive_scattering`, open CALC-18–20)
- RM-6 **cc_system, coupled_chan, cc_calculations, cc_problems, coupled_chan_py** — entrance channel given by
  name (labels of the dressed monomer states and `|l m_l⟩`) instead of an index, labels and fixed
  phases of channels in the datasets, differential cross sections; includes subtasks 5 and 6 of
  RM-7. Open: naming eigenstates of coupled monomer Hamiltonians — designing (new branch from
  `experimental`) — plans/named_channels.md
- RM-7 **cc_dataset, coupled_chan, cc_calculations, coupled_chan_py** — scattering output usable for
  totals over many points: one file per writer with a header (Arrow stream), points
  identified by parameter values, channel table with full `S`, reader with rates in `cc_analysis` —
  done — plans/scattering_output.md
- RM-8 **cc_dataset, cc_calculations, coupled_chan_py** — resume scans: skip points already in the
  dataset; merge a dataset into one Parquet file (subtask 7 of RM-7) — idea

## Usability pitfalls

Obstacles to adding problems and calculations and to reading results, in this workspace or outside
of it, with possible improvements (survey at `f9d4f93`). Not plans yet: an item that is taken up
becomes a plan (`RM-<n>`) or a todo entry, and its row is removed once done. Sizes: S, M, L.

Suggested order: CALC-23 (a panic at one grid point aborts the scan); use from outside: P1, P2, C1, C3,
then P6 to prove it; less boilerplate: C4 with R1 and R2 (one metadata design), then P4 and P3; RM-6 on
its own.

### Problem creation

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| P1 | Helpers every problem needs (`operator_term`, `au_node`, `ScanProblem`, `scan_calculations`) are in the application crate `cc_problems` (PRB-3) | Move them to `cc_system`, `cc_calculations` and `atomic_systems` | S |
| P2 | External crates must match many crates and git dependencies | One facade crate with a `prelude`; it could also hold `AvailableProblems`, so the CLI library no longer needs `cc_problems` | S |
| P3 | Repeated graph code: structure → basis → channels, and lists of curves × maskings (diatom, rotor–atom) | Helpers such as `radial_operator_term` and `radial_term_family(keys, operator, curve)` | M |
| P4 | Each scannable parameter needs a hand-written modifier, so most cannot be scanned (`a_hifi`, `dipole`, `rot_const`) | Modifiers from the derive, e.g. `#[parameter(scan)]`; only special ones by hand | M |
| P5 | Every problem needs a struct, `Default`, `new` and a `calculations` field only to store the map | `Problem::calculations()` as an associated function | S |
| P6 | No template of an external problem | A small tested example crate with its own basis, `main.rs` and input | S |

### Calculation creation

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| C1 | `Calc` is public, but its input has only private fields (CALC-24) | Public accessors, or seal `Calc` and document `SingleCalc` as the extension point | S |
| C2 | Scans can only write files, the grid loop is private | Public `scan` returning results in memory, for tests, optimisation and scripts | M |
| C3 | `scan_calculations` is a fixed list, unclear how to add or drop a calculation | A builder, e.g. `Calculations::standard().with("my calc", …)` | S |
| C4 | `Record` has names and values of the columns in two lists that must match by order | `#[derive(Record)]` with complex numbers and matrices | M |
| C5 | Inputs and modifiers of scattering and reactive scattering are duplicated and differ: only the reactive one scans `entrance` | A shared `CollisionInput` with one set of modifiers | S |
| C6 | Units are converted inside calculations, where bad compound units panic (WS-2) | Convert and check once, when the input is read | M |
| C7 | The toy system is `cfg(test)`, not usable in tests of external calculations | Expose it behind a feature `test-utils` | S |

### Reading results

| ID | Pitfall | Improvement | Size |
|----|---------|-------------|------|
| R1 | `cc_analysis.dataset` reshapes columns by hard-coded names (`wave_function`, `matrices`, `s_value`), so a new calculation needs changes in Python | Shape and complex type in the Arrow field metadata, decoded generically | M |
| R2 | Everything is in atomic units, converted by hand (`* Gauss`, `* GHz`) | Dimension of each column in the metadata; `read_dataset(path, units={"magnetic_field": "Gauss"})` | M |
| R3 | Column `parameter` can be a field or an energy | Save the name of the searched parameter | S |
| R4 | Only the inputs that differ between files are shown | `read_input(path)` with the full input and header | S |
| R5 | Channels are numbered, not named: the CaF example switches `entrance` at a crossing by counting grid points | RM-6 | L |
| R6 | Results cannot be read back in Rust | A reader in `cc_dataset`, also useful for RM-8 | M |
