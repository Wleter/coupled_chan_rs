<!-- synced: 09f326e -->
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
- `available_problems()` — registers the three problems below.
- `AvailableProblems` — name → `Box<dyn DynProblem>`; `insert`, `run`, `problems`, `scheme_for`.

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"`
- `DiatomInBFieldBasis`, `DiatomInBFieldParams` (`Parameters`) — basis recipe and parameters.
- `build` — `CoupledSIDiatomBasis` with hyperfine/Zeeman operators, per-`S` PEC potentials and spin–rotation coupling.
- Modifier registries `diatom_in_b_field_basis_mods`, `…_params_mods`, `…_params_search_mods`; six calculations (terms, levels, adiabats, scattering, bound states, resonances).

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
- `Problem::build` must be a pure function of `(basis_recipe, params)`; it is re-run on basis
  changes within a grid.
- `single channel` bypasses `System` apart from the registry: calculations build a
  `single_chan::CollisionWFunction` from the PEC directly.
