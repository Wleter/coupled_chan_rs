# RM-14: defining a problem with less code

Status: in progress (survey at `7c334f7`, code branch `simplifying`). Takes up P1–P6 and C3 of `usability.md`.

## Goal

A problem is its physics: a structure, a selection of states, and lists of `factor × operator` and `curve × operator`.
First for the author's problems in this workspace, later for external users.

## Why (state at `7c334f7`)

The three multi-channel problems have 343–430 lines without tests, 104–129 of them in `build`:

| ID | Now | Where |
|----|-----|-------|
| D1 | Graph wiring by hand: structure → basis → channels → reduced mass, choice of `no_eq` | all three |
| D2 | A family of radial terms is four nodes: keys, maskings, curves, terms | PECs of diatom, PES of rotor + atom |
| D3 | Local term helpers, `operator_term` duplicated (PRB-5) | rotor + atom, shielding |
| D4 | Every scannable parameter registered by hand; four methods of `ScanProblem` generic over `C`, `params_mods` = `bound_search_mods` everywhere | all three |
| D5 | Struct, `Default`, `new`, `calculations` getter only to store a map | all four |
| D6 | Named channels by hand, see "Named channels"; without them only an index, no fixed phases (CC-5) and no `degeneracy` (PY-1) | diatom, shielding; missing in rotor + atom |

## Decisions

- The graph stays: a plain `fn(basis, params) -> Hamiltonian` would assemble all operators at every grid point.
- `HamiltonianBuilder` is in `cc_system`, which depends on `unit_systems` for factors given as `Scalar` inputs (agreed by
  the author).
- It takes nodes of the structure and the basis instead of a trait of structures: the basis can have a filter of its own
  (identical atoms) or be a basis of another space (dressed molecules).
- Input files do not change.

## Constraints

- A derive of modifiers cannot use a trait of `cc_calculations`: `AtomParams` is in `atomic_systems`, on which
  `cc_calculations` depends. So `modifier.rs` moves to `cc_system`, `GridValue for OrbitalRecipe` and
  `potential_scalings.rs` to `atomic_systems`.
- Scans are opt-in: `Problem::validate` runs once, before the grid, so scanning e.g. `atom_a.a_hifi` of identical atoms
  would break its checks silently. Either such parameters are left out or `validate` runs at every point (open).
- The derives find `cc_system` and `cc_calculations` only as direct dependencies (`cc_derive::crate_path`): a facade
  needs a fallback to its own path.
- An external project does not inherit `opt-level = 3` of the dev profile and `target-cpu=native`; the template has to
  set them (unoptimised multi-channel propagation is 30–70× slower).

## Named channels (agreed by the author, 2026-12-27)

Now a problem gives `ChannelStates { blocks, names }`, all columns and names written out. In `atomic_systems`:
`CoupledSIDiatom::channel_states` (79 lines, with `spin_overlap`, `PairCoefficients`), `atom_eigenstates` (49),
`DressedRotorRotor::channel_states` (47, with `eigenstates_a`, `name_fields`); in the diatom problem also two nodes of atomic
eigenstates and the rule of `degeneracy`. Only a small part of it is specific to the problem:

| Part | Specific? |
|------|-----------|
| Hamiltonian of each particle, built a second time and compared with the terms only by the check in `AsymptoticStates::named` | no: it is the sum of the registered terms of that particle |
| Eigenstates per conserved projection, energies, level numbers | no |
| Labels `f`, `ñ` | only the rule `(projection, rank) -> label` |
| Overlaps of `state a × state b × relative` with the propagation basis | no for a basis of the factors of the particles; Clebsch–Gordan coefficients for coupled ones (`S I`, `(n l) N`) |
| Exchange: label order, forbidden pairs, factor `√2`, sign | no: project the product with ordered labels on the basis, leave out zeros, normalise |
| Fields with suffixes `_a`, `_b`, `level_a`, `level_b` | only the names of the labels |
| `degeneracy` | yes |

Design: the problem declares the separated pair, the library does the rest.

- Each particle: its factors (`FactorId`s), the conserved projection, the names of its labels and their rule; without
  a rule the projection and the rank within it (from 0). The relative motion: its factor, by default `l`, `m_l`.
- `HamiltonianBuilder` knows which asymptotic terms belong to a particle, so its Hamiltonian is their sum times the
  factors. `FactorSpace::subspace` keeps the handles valid, `Basis::eigenstates` gives energies and vectors by projection.
- Coupled propagation bases: a structure with only the factors of the particles, with the same relative motion, plus the
  overlaps of its product states with the propagation basis. Only these overlaps are written by hand.
- `SystemBuilder::channel_states` stays for everything else. Without a declaration: index only, as now.

Decisions and limits:

- Label by rank follows a state only if levels of one projection do not cross. More conserved quantities (parity of `n`)
  go into the block, not into the rank; for `j`, `F1` of the rotor the findings in `named_channels.md` hold.
- Degenerate levels within a block have arbitrary mixtures. They are named if the problem gives a consistent order: an operator that
  is diagonalised within equal levels, i.e. the limit of it as a weak coupling. For atoms it is `s · i`, so `A = 0` is as `A > 0`,
  which `atom_eigenstates` already does (`test_eigenstates_without_hifi`). Without such an operator there are no names: an
  `entrance` given by name is an error that says why, the index still works. Only labels follow that limit; levels that are
  equal for different projections are numbered by the projection.
- The projection on the basis has to give complete channels; in truncated coupled bases (`N`) it does not, there `N`, `M_N`
  are the relative motion (RM-10) and no names if terms couple it to the spins.
- `DressedRotorRotor` has dressed states as factors: its Hamiltonian is diagonal there. Whether the common code replaces its
  own `channel_states` is to be seen in 5b.
- Signs of channels may differ from the present ones if differential cross sections can still be calculated: every particle
  state has one sign for all `l`, `m_l`, and the order of identical particles depends on the labels only, not on energies. A
  sign common to all partial waves of a pair of states cancels in them. To be tested in 5a and 5b.
  Such a sign can already change between fields: the largest coefficient of an atomic state is made positive, and two can be equal.
- Without a rule an entrance is given by its index, or by `l`, `m_l` and the projection and rank of each particle.

## Subtasks

Order: 1, 5, 3, 4: channels before use from outside, as they are part of its API.


1. Less ceremony (S) — done: `Problem::calculations()` is associated, `ScanProblem` merged into `Problem`
   with defaults of the modifiers (parameters → bound-state searches → levels → none) and `standard_calculations`, problems are
   unit structs (D4 partly, D5). Schemas of all four problems identical to `4daa4e9`. Lines without tests: diatom 265,
   shielding 350, rotor + atom 306, single channel 160.
2. `HamiltonianBuilder` (D1–D3):
   - 2a. builder, `ScalarSource`, `structure_node`; rotor + atom ported — done (matrices, factors, curves
     bitwise equal to `7c334f7`; 421 → 353 lines without tests, `build` 112 → 85).
   - 2b. `projection` and `l_parity` as one flattened struct in `atomic_systems`, used by the three problems — done
     (`StateSelection`; the schemas of the three problems equal those of `1e56aba`).
   - 2c. diatom and molecule shielding ported; `operator_term`, `register_atom`, `au_node`, `zeeman_node` removed from
     `common`, `spin_spin_term` takes the `HamiltonianBuilder`, `au` moved to `cc_system` (PRB-5, part of PRB-3) — done
     (all three problems bitwise equal to `fc5340c`, with channel states and names). Lines without tests
     since `7c334f7`: diatom 343 → 292, shielding 430 → 380, rotor + atom 421 → 335, `common` 256 → 166.
3. Modifiers from the derive (M) — todo. The moves above, then `#[parameter(scan)]` with an optional name and a flag for
   bound-state searches (D4).
4. Use from outside (M) — todo. Facade crate with a prelude, `AvailableProblems` out of `cc_problems`, a small tested
   example crate with its own basis.
5. Named channels (D6) — todo, design above:
   - 5a. common code for bases of the particles' own factors: projection, exchange, names, fields; tested on two atoms in
     `|m_s⟩|m_i⟩` factors, homo- and heteronuclear, against `atom_eigenstates` and the diagonalised Hamiltonian.
   - 5b. coupled bases by overlaps; `CoupledSIDiatom` ported, compared with the present `channel_states`; shielding if it fits.
   - 5c. particles declared on `HamiltonianBuilder`, `degeneracy` rule; diatom problem ported.
   RM-10 (rotor + atom) then needs the labels of the rotor and the overlaps of `(n l) N` only.
