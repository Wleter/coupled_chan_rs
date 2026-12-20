<!-- synced: 5b08706 -->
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
- `available_problems()` — registers the three problems below (`diatom in B field` as
  `GraphProblem`).
- `AvailableProblems` — name → `Box<dyn DynProblem>`; `insert(impl DynProblem)`, `run`,
  `problems`, `scheme_for`.

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"` (graph `Problem`, RM-1 6b)
- `DiatomInBFieldBasis` (flattened `DiatomRecipe`, `projection`, `l_parity`),
  `DiatomInBFieldParams` (`b_field`, nested `AtomParams` ×2, `red_mass`, `pecs`, `scalings`,
  `spin_orbit`) — both `GraphParameters`, same JSON as before.
- `validate` — a curve for every total electronic spin (error, not a panic).
- `build` — nodes: `CoupledSIDiatom` space (from the recipe), basis (identical-atom symmetry if
  homonuclear, projection, `l` parity; blocked by `l`), channels, reduced mass; asymptotic terms
  `atom_{a,b}.{hifi,zeeman_e,zeeman_n}` (factor nodes in atomic units, blocks via private
  `blocks`/`register_atom`); radial terms per `S` named `"{S}"` (projector maskings and scaled
  curves in separate nodes, zipped) and `spin_rot_coupling` (`second_order_so` with
  `spin_spin_curve`).
- Registries `diatom_in_b_field_basis_mods` (`l`), `diatom_in_b_field_params_mods`
  (`magnetic_field`, `red_mass`, `pec_scaling`; also the search registry); six calculations
  (terms, levels, adiabats, scattering, bound states, resonances) on `cc_calculations::graph`.
- Tests: `validate`, system layout and the `l` modifier. Outputs checked against `21883f0` with
  the CLI (inputs in the testing worktree `cmp/`).

### `src/problems/rotor_atom_in_b_field.rs` — `"rotor + atom in B field"`
- `RotorSpinParams`, `RotorParams`, `RotorAtomInBFieldParams` — parameters; basis recipe `TRAMRotorAtomBasisRecipe`.
- `build` — `TRAMRotorAtomBasis` grouped by `l`; atom, rotor, spin–rotation operators; `pes_s_{S}_lambda_{λ}` potentials.
- Basis/params/params-search modifier registries; same six calculations as the diatom problem.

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
