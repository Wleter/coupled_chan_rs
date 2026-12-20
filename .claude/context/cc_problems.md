<!-- synced: 74cd1b9 -->
# cc_problems

Concrete problem definitions run by the CLI: each implements `cc_calculations::Problem` (input
types, Hamiltonian construction from `atomic_systems` building blocks, and a name → calculation
map with allowed grid modifiers). Re-exports the crates a problem user needs.

**Depends on (internal):** `cc_calculations`, `atomic_systems`, `cc_system`, `coupled_chan`,
`hilbert_space`, `spin_algebra`, `unit_systems` ·
**Used by:** `coupled_chan_cli`.

## Files

### `src/lib.rs`
- `pub mod problems`; re-exports `atomic_systems`, `cc_calculations`, `cc_system`, `coupled_chan`, `hilbert_space`, `spin_algebra`, `unit_systems`.

### `src/problems.rs`
- `available_problems()` — registers the three problems below (the two B-field ones as
  `GraphProblem`).
- `AvailableProblems` — name → `Box<dyn DynProblem>`; `insert(impl DynProblem)`, `run`,
  `problems`, `scheme_for`.

### `src/problems/common.rs` — shared by the graph problems
- `FieldProblem: Problem` (trait) — `basis_mods<C>`, `params_mods<C>` (also the search
  registry), `magnetic_field<C>`; `field_calculations::<P>()` — the six calculations (terms,
  levels over field, adiabats, scattering, bound states, resonances) from them.
- Public helpers (for problems outside the workspace too; final home: PRB-3): `au`,
  `au_node(graph, input)`, `zeeman_node(graph, b, g)`, `Structure<S>` =
  `(Arc<FactorSpace>, S)`, `operator_term(builder, name, factor, (structure, basis), op)` (blocks
  node + asymptotic term), `register_atom(builder, nodes, prefix, (AtomParamsInputs, b_field),
  (hifi, zeeman_e, zeeman_n))`.

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"` (graph `Problem`, RM-1 6b)
- `DiatomInBFieldBasis` (flattened `DiatomRecipe`, `projection`, `l_parity`),
  `DiatomInBFieldParams` (`b_field`, nested `AtomParams` ×2, `red_mass`, `pecs`, `scalings`,
  `spin_orbit`) — both `GraphParameters`, same JSON as before.
- `FieldProblem` impl: basis `l`; params `magnetic_field`, `red_mass`, `pec_scaling`.
- `validate` — a curve for every total electronic spin (error, not a panic).
- `build` — nodes: `CoupledSIDiatom` space (from the recipe), basis (identical-atom symmetry if
  homonuclear, projection, `l` parity; blocked by `l`), channels, reduced mass; asymptotic terms
  `atom_{a,b}.{hifi,zeeman_e,zeeman_n}`; radial terms per `S` named `"{S}"` (projector maskings
  and scaled curves in separate nodes, zipped) and `spin_rot_coupling` (`second_order_so` with
  `spin_spin_curve`).
- Tests: `validate`, system layout and the `l` modifier. Outputs checked against `21883f0` with
  the CLI (inputs in the testing worktree `cmp/`).

### `src/problems/rotor_atom_in_b_field.rs` — `"rotor + atom in B field"` (graph, RM-1 6d)
- `RotorAtomInBFieldBasis` (flattened `RotorAtomRecipe`, `projection`, `l_parity`);
  `RotorSpinParams`, `RotorParams` (nested, `GraphParameters`), `RotorAtomInBFieldParams`
  (`b_field`, `red_mass`, `rotor_spins`, `atom`, `rotor`, `pes`, `scalings`, `spin_orbit`); same
  JSON as before.
- `FieldProblem` impl: basis `n_max`, `l_max`, `n_tot` (keeps the `TotalRotationRecipe` kind);
  params `magnetic_field`, `red_mass`, `pes_scaling`.
- `validate` — a surface for every total electronic spin of rotor and atom.
- `build` — `RotorAtom` space, basis (projection, `l` parity; blocked by `l`); 15 asymptotic
  terms with the old names (`atom.*`, `rotor_energy`, `rotor_energy_distortion`, `rotor.hifi_a/b`,
  `rotor.zeeman_e`, `rotor.zeeman_n_a/b`, `rotor.aniso_hifi_a/b`, `rotor.e_rot`,
  `rotor.n_a/b_rot`; private `constant_term`/`zeeman_term`); radial `pes_s_{S}_lambda_{λ}`
  (`(S, λ)` list node, λ ascending; maskings and scaled components zipped) and
  `spin_rot_coupling`.
- Tests: `validate`, system layout and the `l_max` modifier.

### `src/problems/single_chan.rs` — `"single channel"`
- `SingleChanBasis`, `SingleChanParams` — `build` gives a one-element basis with no operators or potentials.
- Calculations `pec scan`, `scattering scan`, `bound states scan`, with local input/output types.
- `SingleChanPropagator` (serde: `JohnsonLogDeriv`, `AiryLogDeriv`) implements
  `SingleChanLogDerivMethod`; boundaries are `cc_calculations` `scattering::Boundary`.
- Bound states: local `BoundStateCalcInput` (`setup()` → `single_chan::bound::BoundSetup`) and
  `BoundStateCalc` on `cc_calculations` `dependant_search` / `locate_states` / `bound_region` /
  `BoundSearchSettings` / `WaveFunctionData`.

## Conventions and invariants

- Calculation and modifier names are the user-facing strings in input JSON; `schema()`
  advertises them.
- Old-API problems: `Problem::build` must be a pure function of `(basis_recipe, params)`; it is
  re-run on basis changes within a grid. Graph problems build once; changes go through inputs.
- `single channel` bypasses `System` apart from the registry: calculations build a
  `single_chan::CollisionWFunction` from the PEC directly.
