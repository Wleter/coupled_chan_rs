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
