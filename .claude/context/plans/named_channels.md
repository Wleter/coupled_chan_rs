# RM-6: named channels with fixed phases, differential cross sections

Status: designing; to be done on a new branch from `experimental`. Takes over subtasks 5 and 6 of RM-7
(`scattering_output.md`).

## Goal

- Channels are named by the states of the monomers and `|l m_l⟩` (`|f1 m_f1⟩|f2 m_f2⟩|l m_l⟩` for diatoms,
  `|ñ1 m_n1⟩|ñ2 m_n2⟩|l m_l⟩` for molecule pairs). `entrance` is given by such a name instead of an index, and the names
  are written to the channel table of the datasets.
- The phases of the channels are fixed, so that differential cross sections can be calculated from saved S matrices.

## Why (limits of the output of RM-7)

- Channels have `l`, threshold and state number, but no `m_l` or name of the state.
- Channel numbers are not stable: closed channels are dropped, so positions shift when a threshold opens; `index` and
  `state` follow the order of the thresholds, and the input `entrance` changes state at a level crossing.
- States are told apart by threshold only (`AsymptoticChannel::state`): different states of equal energy, such as `±m`
  in an electric field, count as one, and `cc_analysis.rates` sums them.
- Phases and degenerate channels are arbitrary (CC-5): eigenvectors of the asymptotic Hamiltonian have an arbitrary sign,
  separately in each `l` block, and equal-energy channels (e.g. different `m_l`) are arbitrary mixtures. Totals over a
  state do not depend on this. Differential cross sections interfere different `l`, so the saved full `S` is not enough
  for them. Do this before large production runs meant for differential cross sections.

## Design (proposed)

- Diagonalise the *monomer* Hamiltonian once and use the same eigenvectors for every `l m_l`, instead of each `l` block of
  the pair; this removes the mixing of `m_l` and makes signs agree between `l` blocks.
- Fix the remaining sign as `FactorTransform` already does (largest component positive); a sign common to all `l m_l` of a
  state cancels in `|f|²`.
- The label is that of the monomer state plus `l m_l`.
- In the datasets, `m_l` and the state label are new nullable columns, and a header entry says that the phases are fixed;
  without the entry they are arbitrary.

## Open questions

- Naming eigenstates of coupled monomer Hamiltonians (rotation + spins + fields), where no quantum number but the
  projection is exact: e.g. rank within a conserved-projection block correlated to a reference limit (as `ñ` now), or
  largest overlap with a chosen reference coupling scheme. To be settled first.

## Subtasks

1. [ ] Named channels with fixed phases (CC-5); labels in the channel table (RM-7 subtask 5). To be split after the
   naming is settled.
2. [ ] `cc_analysis`: differential cross sections (RM-7 subtask 6). Test: their integral gives `σ`.
