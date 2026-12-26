# RM-12: one basis type, transforms as nested bases

Status: subtasks done, follow-ups below open; code branch `simplifying`, context branch `simplifying_context`.

## Goal

A smaller `hilbert_space` API without losing functionality: the crate is a general library, so a feature is not dropped
because the workspace doesn't use it at the moment.

## Why (state at `59e375a`)

- Two mechanisms make new states from old ones: `FactorTransform` (one factor) and `TransformedBasis` (whole basis), plus
  nested spaces (`push_basis`, `lifted`, `InnerState`). `assemble*` and `Channels::of_*` exist twice.
- Operators have to be carried through every transform (`FactorOperator::transformed`), so `DressedRotorRotor` keeps three
  spaces and two transforms.
- `FactorTransform` replaces one factor only; dressing rotation and spins together (RM-4) needs several.

## Design

1. **One `Basis<K>`**: its states are product states or combinations of them. `select` gives product states;
   `combined(states)` arbitrary orthonormal combinations; `symmetrised(exchange, key)` states of definite exchange symmetry;
   `eigenstates(&operator)` eigenstates per block with energies, `truncated(..)` keeps some of them.
   `assemble`, `assemble_blocks`, `assemble_between` work for all; pure product bases keep the direct assembly.
2. **A factor of a space can be a basis of other factors**, so the space knows the transform and operators are never
   transformed:
   - `space.subspace([ids])` — space of some of the factors, same keys (handles stay valid);
   - `space.replaced(&basis, labels) -> (FactorSpace, FactorId<L>)` — the factors of `basis` become one factor;
   - `push_basis(&basis, labels)` — the same for building bottom-up;
   - `FactorOperator::from_matrix(id, matrix)` — a matrix from elsewhere on one factor.
3. **Operators are written in the original handles.** Assembly finds the factors a part acts on:
   - ordinary factors: as before;
   - factors inside one basis factor `d`: matrix `UᵀAU` on `d`, calculated once per assembly;
   - factors inside `d` and others (non-separable): `d` expanded into its terms, only for the states in use.

| Before | After |
|---|---|
| `TransformedBasis`, `assemble_transformed*`, `Channels::of_transformed` | `combined`, `symmetrised` (subtask 1) |
| `FactorTransform::eigen` | `eigenstates` + `replaced` |
| `FactorTransform::new`, `sparse` | `combined` + `replaced` |
| `FactorOperator::transformed`, `lifted` | not needed, done by the assembly |
| `InnerState` labels `p.bra[e]` | the handle `e` itself |
| `spin_algebra::coupling` | the same function, returning a `Basis` |

## Pitfalls

- `A(n) ⊗ B(s)` with `n`, `s` in one basis factor: assembly has to form `Uᵀ(A⊗B)U`; the product of `UᵀAU` and `UᵀBU` is wrong
  after truncation. Parts sharing a basis factor are merged first; needs its own test.
- The label of an inner factor has no single value in a combined state, so reading it panics; filters use the labels of the
  basis factor.
- The identity on a basis factor requires orthonormal states: `combined` checks them.
- Non-separable operators cost time with the number of terms per state (replaces the guard `with_dense_limit`): benchmark.
- `UᵀAU` is recalculated by every `assemble`; an optional method calculating it in advance was tried for shielding (dipole–dipole
  assembled twice) and gained nothing.
- Identical particles need the same `U` on different factors, up to rounding: `combined` with the terms of the first.
- Signs of eigenvectors stay as in `FactorTransform::eigen` (largest component positive), or the phases of saved S matrices change.

## Decisions of the author (2026-12-26)

- Start from `hilbert_space`; functionality is kept even if unused in the workspace (transforms of existing spaces,
  non-separable operators).

## Subtasks

Each compiles and is reviewed on its own.

1. [x] One `Basis`: `combined`, `symmetrised`; callers ported (`cc_system`, `atomic_systems`, `cc_problems`). States of a
   combined basis have no labels of their own: they are identified by block key and order.
2. [x] `eigenstates`, `truncated` (not used by the callers yet: subtask 5).
3. [x] `subspace`, `replaced`, `from_matrix` and the assembly, next to the old transforms; tests: equal matrices of both.
   - [x] 3a: operators inside a nested factor (nesting in nesting included). The nested factor takes the position of the first
     replaced factor. Positions of the others can change, so factors are looked up by key (`FactorSpace::position`).
   - [x] 3b: parts acting inside and outside of a nested factor, or in several nested factors. Benchmark
     `benches/nested_factor.rs`, `n · l` as one part with dressed `n`, median against the old transform: 0.23 / 0.81 ms
     (`n_max` 2), 3.2 / 74 ms (4), 25 ms / 1.26 s (6, 455 states). Separable: not slower. So neither processing in chunks
     nor calculating `UᵀAU` in advance is needed for now.
4. [x] One way to read labels: `ProductState` (`x[id]`, `x.index_of(id)`), in place of `ProductLabels`, `space.label`,
   `basis[(i, id)]` and `element[id.index()]`. The last one was silently wrong in a space with shifted factors, so the
   positions in handles are private now. `InnerState` reads its labels through it until subtask 5.
5. [x] Callers ported (atom, rotor, rotor pair, `spin_algebra::coupling`), old transforms, `lifted` and `InnerState` removed.
   Against subtask 4: atoms bitwise equal; six shielding configurations with equal names, signs, thresholds and `U`, maskings
   up to a relative 6e-16; building them takes 0.4 to 1.0 of the time.

## Follow-ups, separate plans once taken up

- Product channels: one function that gives `ChannelStates` from the eigenstates of both particles and an overlap, in place of
  the `channel_states` of `CoupledSIDiatom` and `DressedRotorRotor`; best before RM-10.
- Helpers for `build` (P3, P5 in `usability.md`).
