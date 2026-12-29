# RM-14: defining a problem in steps that are easy to follow

Status: in progress (survey at `7c334f7`, code branch `simplifying`). Takes up P1–P6 and C3 of `usability.md`.

## Goal

A problem is its physics: a structure, a selection of states, and lists of `factor × operator` and `curve × operator`.
First for the author's problems in this workspace, later for external users.

"Simple", "complex" and "simplifying" have the author's meaning, see the skill `shared-vocabulary`: the steps to get what I
want are known, each follows from the previous one. Fewer lines are not the goal.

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

- The derive of modifiers generates an impl of `cc_calculations::Scan`, so it works in the problems, but not in `atomic_systems`, on which
  `cc_calculations` depends. For `AtomParams` the trait can be implemented by hand in `cc_calculations`. Nothing has to move to `cc_system`.
- Scans are opt-in. `Problem::validate` runs on the file and at every grid point, so parameters that can make the inputs invalid,
  e.g. `atom_a.a_hifi` of identical atoms, can be scanned in grids. It does not run after changes inside a calculation, so
  such parameters must not be in `bound_search_mods`.
- The derives find `cc_system` and `cc_calculations` as direct dependencies or in the facade `coupled_chan_rs`
  (`cc_derive::crate_path`), so the facade has to keep the names of the crates for its modules.
- An external project does not inherit `opt-level = 3` of the dev profile and `target-cpu=native`; the README of
  `example_problem` says how to set them (unoptimised multi-channel propagation is 30–70× slower).

## Named channels (steps by the author, 2026-12-28)

Wanted: the eigenstates of atom + atom with names, and an S matrix whose signs are consistent between partial waves, so that
differential cross sections can be calculated from it. Names and signs are fixed on the atoms, before the pair:

1. **Atoms.** Diagonalise `H_a` in `|m_sa m_ia⟩` and `H_b` in `|m_sb m_ib⟩`, separately for every `m_f`. This gives the energies
   `E_a`, `E_b`, the eigenvectors as columns `v_a`, `v_b`, and a name `(f, m_f)` of each column: `f` by the order of the energies.
2. **Products.** `V = v_a ⊗ v_b`. The column `(i, j)` has the name `(f_a, m_f_a) + (f_b, m_f_b)` and the threshold `E_a_i + E_b_j`.
3. **Transformation.** `T = ⟨S M_S, I M_I | m_sa m_ia m_sb m_ib⟩`, only Clebsch–Gordan coefficients. It does not depend on the
   field or other parameters of the Hamiltonian.
4. **Channels.** `U = T V` in the basis `|S M_S⟩|I M_I⟩|l m_l⟩`, the same for every `l`, `m_l`; only the columns with the chosen
   total projection.
5. **S matrix.** Propagate as now and match in the channels `U`.

Consequences:

- The Hamiltonian of the pair is not diagonalised. `Uᵀ H U` has to be diagonal with `E_a_i + E_b_j`, which is the check that
  the atoms and the pair have the same terms.
- The same `v_a`, `v_b` for all `l`, `m_l` give consistent signs, and equal thresholds need no special treatment: at `B = 0`
  the names still have definite `m_f`, `m_l`.
- Identical atoms need one more rule in step 4: only the rows `S`, `I` allowed for `l`; the columns `i ≤ j` in the order of the
  names, not of the energies; columns with `i < j` times `√2`; columns with `i = j` that vanish are left out.
- For another pair `H_a`, `H_b`, the names of their levels and `T` change. In a basis of the particles' own states `T = 1`.
- The diatom stays in `S`, `I`.

Steps 2–4 are the same for every pair, so they are one general function, `cc_system::named_channels` (asked for by the author): a
problem gives the names and vectors of both particles and `T`.

Not done anywhere yet: the differential cross section itself (RM-11), the sum over `l m_l`, `l' m_l'` and all total projections
with spherical harmonics. No step above is needed for integral cross sections except for the names.

Decisions that hold:

- `A = 0` is treated as `A > 0`, which gives a consistent order of the levels. `g_n = 0` alone does not make levels degenerate.
- If levels of a particle cannot be told apart, an entrance given by name is an error that says why; the index still works.
- Signs of channels may differ from the present ones if differential cross sections can still be calculated.

### First attempt (subtasks 5a-5c), reverted

It made the names out of constructed channel vectors: `Particle`, `ParticleStates`, `RelativeMotion`, `SeparatedPair` in
`cc_system`, products of particle states projected on the basis, `particle_term` and `separated_pair` on `HamiltonianBuilder`.
Reverted at the author's request, because:

- it was chaotic to follow: a user who wants names had to learn overlaps, projections, exchange and signs;
- only atom + atom used it, which had names already. Molecule shielding and rotor + atom in `(n l) N` did not fit;
- it moved code into the library and aimed at fewer lines, which was not the goal.

Before it, an attempt to relate the `S I` basis to uncoupled spins by a separate `Recoupling` type was rejected for the same reason.

Findings that stay valid:

- The diatom in uncoupled spins `|s_a m⟩|i_a m⟩|s_b m⟩|i_b m⟩|l m_l⟩`, symmetrised for identical atoms, was chosen by the author
  over `S I` and worked, then was reverted with the rest. Against `S I` for 6Li2: levels equal within 1e-14, S matrix within
  2e-11 for `l = 0`; for `l ≤ 4` with spin-spin (35 channels) 4e-7, 3e-11 with finer steps; equal run times (35 and 65 channels).
- In that basis the occupations and wave functions of bound states are per uncoupled state, so singlet and triplet fractions
  can't be read from them.
- `a_bg` of the 891 G resonance in `test_resonances` has a numerical error of about 2e-6 (rms over 12 nearby search settings,
  worst 4.9e-6) in both bases, as large as the tolerance of the test: any harmless change can make it fail.

### Open questions

1. Does the shielding of molecules follow the same steps? Answered: yes, with `v_a = v_b = 1` and `T` the coefficients of the products
   in the symmetrised states (not `T = 1`). Tried with equal results, reverted by the author: not much gain, shielding keeps its
   own `channel_states`.
2. Apart from names, what is hard to follow in a problem: graph nodes (`derived!`), `HamiltonianBuilder`, spaces and factors,
   or modifiers? Decides subtask 6.

## Subtasks

4 (which includes 3) and 5 are done, 6 is dropped.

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
3. Modifiers from the derive (M) — done as 4e (2026-12-29).
4. Use from outside — done (branch `experimental`), one reviewed subtask at a time (split agreed 2026-12-29). Tried with a
   crate outside the workspace: it builds and runs, but `derive(Parameters)` fails without `cc_system` as a direct dependency.
   - 4a. Helpers out of `cc_problems` (S): `spin_spin_term`, `atom_eigenstates_node` to `atomic_systems`, `AvailableProblems` to
     `cc_calculations`; `available_problems()` stays. The CLI commands do not change (PRB-3, P1) — done.
   - 4b. Facade crate `coupled_chan_rs` (S): re-exports the library crates, small `prelude`; the derives look for the direct
     dependency first, then for the facade (P2) — done.
   - 4c. Example project (S–M): workspace member that depends on the library only through the facade, with its own basis, `main.rs`,
     inputs and tests (P6) — done: `example_problem/`, atom with fine structure + structureless atom. First a project outside the
     workspace built by nested cargo in a test: dropped (first build 5 min, 2.2 GB, a second `Cargo.lock`).
   - 4d. Extending calculations (S): `SingleCalc` documented as the extension point and shown in the example
     (CALC-24, C1, C3) — done: steps in the docs of `SingleCalc`, `excitation scan` in `example_problem/src/excitation.rs`. No
     builder of calculations, the map of `standard_calculations()` is changed directly. `Calc` is not sealed (decision
     of the author): it is needed to connect grid points or control the output, so `TypedProblemInput` is public.
   - 4e. Modifiers from the derive (M, P4): less verbose, but explicit for every parameter. The author's reason for explicit
     lists: some parameters are not suitable for bound-state searches, and some are useless for levels scans
     (e.g. scalings of the potentials). Agreed syntax: `#[parameter(scan(levels, bound_search), name = "magnetic_field")]`; `scan` alone is for
     the grids of scattering, bound states and resonances, `levels` and `bound_search` are added independently, no attribute: not
     scannable. Modifiers that do more than set a field stay written by hand.
     - 4e-1. The attribute — done: trait and derive `Scan` with `ScanKind` in `cc_calculations`, required of `BasisRecipe` and `Params`. The
       modifiers do not move to `cc_system`, which gets no new dependencies. The four functions of `Problem` no longer default to each other; a
       hand-written recipe used by two of them is a function of its own. Fields marked inside a `nested` one are not scannable. Names and quantities
       of the modifiers of all four functions and the schemas identical to `4dd8630` (four problems and the example). Lines of modifier code (functions and
       attributes): diatom 23 → 22, rotor + atom 37 → 36, shielding 34 → 21, single channel 16 → 11, example 20 → 4.
     - 4e-2. `validate` at every grid point, with its error in the row of the point — done: `Parameters::read_inputs`, `SystemInputs::read`,
       `validate_inputs`. Cost on 6Li2 (`levels scan`, sequential): 123 → 126 µs per point. Decision of the author: the fields of `AtomParams`
       (`a_hifi`, `g_e`, `g_n`) are not scannable until this is needed. Then: `Scan` for `AtomParams` implemented in
       `cc_calculations`, because `atomic_systems` cannot depend on it, with names like `atom_a.a_hifi`;
       `problems/diatom_in_b_field/tests/atom_scans.rs` shows that such scans are safe.
   - 4f. Each problem as a crate of its own (M, idea of the author, 2026-12-29) — done: `problems/{diatom_in_b_field, molecule_shielding,
     rotor_atom_in_b_field, single_channel_problem}`, which depend only on `coupled_chan_rs`. `cc_problems` is removed altogether (decision of the
     author); `coupled_chan_cli` has a feature for each problem, all default, and `available_problems()`. The crate of "single channel" is
     not called `single_chan`, because the library crate has this name and cargo rejects two packages of one name in a workspace. Schemas identical to `7b3e956`. Imported outside the prelude by all four problems
     and the example: only `Interactions` and `Mass`. `Interactions` and all physical quantities were then added to the prelude.
5. Named channels (D6), the steps above, one reviewed subtask at a time:
   - 5a. step 1 — done (`AtomEigenstates`: `products`, `names`, `energies`, `vectors`). Names, levels and order equal to `384bac4`,
     vectors within 2e-15 up to a sign. The sign rule is the former one, largest coefficient in `|(s i) f m_f⟩` positive; nothing
     wanted needs it, so it can be dropped to shorten `atom_eigenstates`, which the author finds a bit long.
   - 5b. steps 2–4 — done: `named_channels`, `CoupledSIDiatom::transformation`; replaces
     `CoupledSIDiatom::channel_states`. Names, levels equal to `c98c064`, S matrix within 1e-12.
   - 5c. — done. `build` of the diatom problem has the steps in this order after the Hamiltonian; `T` in a node that does not depend
     on the field, from `atom_products` (split off `atom_eigenstates`). Results as in 5b, run time as in `c98c064`.
   - 5d. Names without consistent signs, for problems that need no differential cross sections (wanted by the author): the problem gives
     only names and energies (`ChannelEnergies`), the Hamiltonian is diagonalised, names follow by energy. Channels of equal energy are
     arbitrary mixtures: named in the order of labels and marked, error only as the entrance of a scattering calculation (option A, chosen
     by the author).
     - 5d-1. `cc_system` — done: `SystemBuilder::channel_energies`, `AsymptoticStates::{signs_given, mixed}`. Used by no problem yet.
       Tried on 6Li2 (35 channels, 0–800 G): names, levels equal to those with given states; sums of `|S|²` over channels of equal energy
       within 8e-8, single elements inside such a group differ up to order 1 (also in a field, as `g_n = 0` leaves two pairs degenerate).
     - 5d-2. `cc_calculations`, `cc_analysis` — done: columns `signs_given` and `channels.mixed`; error for a mixed entrance of
       channels with names in scattering and reactive scattering, not in bound states and adiabats, which need only its threshold.
       `cc_analysis`: `SMatrix.signs_given`, `mixed` (`None` in older files), `find` rejects mixed channels.
   RM-10 (rotor + atom) is on hold.
6. Read `build` of each problem from top to bottom and fix the places where a step does not follow from the previous one —
   dropped: the author finds the problems fine as they are (2026-12-28).
