# Roadmap

Index of planned work. Each plan has an ID and a few words here; a plan that has been designed
has its own file in `plans/` (decisions, open questions, subtasks with status). Read this index
whole; read a plan file only when working on it.

- Index line: `- <ID> **<crates>** — <a few words> — <status>[ — plans/<file>.md]`.
- IDs are `RM-<n>`, never reused. Status: `idea`, `designing`, `in progress (branch …)`, `done`.
- A plan is removed from the index once done and merged into the working branch; its file goes with it
  (lasting decisions move to the crate files). Removed: RM-1, RM-7.

## Plans

- RM-2 **hilbert_space** — continuous factors (e.g. `r`) represented on a DVR grid or another
  finite basis, so the radial coordinate can enter the same basis/operator model as the discrete
  factors — idea (fits the present model as a factor with dense operators)
- RM-3 **cc_matrix_utils, hilbert_space, coupled_chan, cc_propagator** — backend-agnostic matrix
  type, so the linear-algebra backend (faer now; nalgebra, ndarray, …) can be switched in one place
  instead of naming `faer::Mat` everywhere. Must cover the allocation-free in-place routines with
  preallocated scratch of the propagators (the blocker noted in `cc_matrix_utils.md`). Replaces the
  unused `MatrixLike`/`MatrixCreation` traits (MATU-3); `hilbert_space` is
  faer-only — idea
- RM-4 **atomic_systems, problems** — spins in `molecule shielding`: the rotor spins `s`, `i_a`,
  `i_b` with their monomer terms (spin–rotation, hyperfine, Zeeman if a magnetic field is added)
  instead of spectators; the dressing then has to act on the rotation and spin factors together
  (only the total projection conserved), so `RotorRotation::dressing` and its `ñ` labelling by
  rank per `m_n` need a generalisation (see RM-10 for the labelling) — idea
- RM-5 **cc_propagator, cc_calculations, problems** — reactive (absorbing) short-range boundary
  condition, e.g. a fully absorbing log-derivative at `r_min` for loss in shielding, instead of
  the classically forbidden start — in progress (branch `experimental`; calculation in
  `cc_calculations::calculations::reactive_scattering`, open CALC-19)
- RM-6 **cc_system, coupled_chan, cc_calculations, cc_problems, coupled_chan_py** — entrance channel given by
  name instead of an index, names and fixed phases of channels in the datasets — done (branch `experimental`)
  for `diatom in B field` and `molecule shielding`; the rest is RM-10 and RM-11, which use its file —
  plans/named_channels.md
- RM-8 **cc_dataset, cc_calculations, coupled_chan_py** — resume scans: skip points already in the
  dataset; merge a dataset into one Parquet file — in progress (branch `experimental`; `--resume` is done, merging open) — plans/resume.md
- RM-9 **cc_system, coupled_chan** — cache the block diagonalisation of the asymptotic Hamiltonian (the
  energy-independent part of `Asymptote::new_angular_blocks`) as a system output — done with RM-6, subtask 1b (`System::asymptotic_states`)
- RM-10 **atomic_systems, problems** — channel names and fixed phases for `rotor + atom in B field`, with the
  complete and the truncated `N` basis; only the index works until then — on hold (the names and labels are
  decided) — plans/named_channels.md, "Rotor + atom"
- RM-11 **coupled_chan_py** — differential cross sections from the saved S matrices, for problems with named
  channels; independent of RM-10 — done (branch `experimental`) — plans/named_channels.md, "Differential cross sections"
- RM-12 **hilbert_space, spin_algebra, atomic_systems, cc_system, cc_problems** — one basis type of product states or their
  combinations, transforms as bases nested in a space instead of transformed operators — done (branch
  `simplifying`), follow-ups in the plan — plans/basis_api.md
- RM-13 **coupled_chan_py, cc_calculations, cc_derive** — saving and reading results with less code: one `read` with
  units and plots, columns that describe themselves, `derive(Record)` — done (branch `simplifying`) — plans/results_api.md
- RM-14 **cc_system, problems, cc_calculations, atomic_systems, cc_derive** — defining a problem in steps that are easy to follow:
  `HamiltonianBuilder`, named channels as steps or by energy, use from outside, modifiers from the derive — done (branch `experimental`) — plans/problem_api.md

- RM-15 **problems, cc_system** — `custom` and `custom single l` problems: Hamiltonian terms and interactions as matrices in the input — done (branch `experimental`) — plans/custom_problem.md
- RM-16 **problems** — matrices of the `custom` problems from numpy files (`.npy`), as an alternative to lists in the input — idea — plans/custom_problem.md
- RM-17 **single_chan, cc_calculations, coupled_chan_py** — wave functions saved as quintic splines through fewer points,
  with accurate integrals — done (branch `experimental`) — plans/wave_functions.md

- RM-18 **problems, atomic_systems** — `microwave shielding`: molecules dressed by one or more microwave fields (σ+, σ−, π) with photon-number
  factors, optionally in a static field — in progress (branch `experimental`) — plans/microwave_shielding.md

Obstacles to creating problems and calculations and to reading results, not yet plans:
`plans/usability.md`.
