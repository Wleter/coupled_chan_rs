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
- RM-6 **cc_system, cc_calculations, cc_problems** — entrance channel given by name (labels of the
  dressed monomer states and `|l m_l⟩`: `|f1 m_f1⟩|f2 m_f2⟩|l m_l⟩` for diatoms,
  `|ñ1 m_n1⟩|ñ2 m_n2⟩|l m_l⟩` for molecule pairs) instead of an index. Open: naming eigenstates
  of coupled monomer Hamiltonians (rotation + spins + fields), where no quantum number but the
  projection is exact — e.g. rank within a conserved-projection block correlated to a reference
  limit (as `ñ` now), or largest overlap with a chosen reference coupling scheme — idea;
  also needed by RM-7 (labels and fixed phases of channels, see its plan)
- RM-7 **cc_dataset, coupled_chan, cc_calculations, coupled_chan_py** — scattering output usable for
  totals over many points: one file per writer with a header (Arrow stream), points
  identified by parameter values, channel table with full `S`, reader with rates in `cc_analysis`;
  shares named channels with RM-6 — in progress (branch `save_format`) —
  plans/scattering_output.md
