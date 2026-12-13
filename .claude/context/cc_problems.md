<!-- synced: ee97779 -->
# cc_problems

Concrete problem definitions run by the CLI: each implements `cc_calculations::Problem` (input
types, Hamiltonian construction from `atomic_systems` building blocks, and a name → calculation
map with the grid modifiers it allows). Also re-exports the crates a user of the problems needs.

**Depends on (internal):** `cc_calculations` (`Problem`, calcs, modifiers), `atomic_systems`
(bases, operator/potential specs, interactions), `cc_system`, `coupled_chan`, `hilbert_space`,
`spin_algebra`, `unit_systems`, `cc_math_utils` (`brent_root_method` in `single_chan.rs`),
`cc_qol_utils` (declared, unused) · **Used by:** `coupled_chan_cli`.

## Files

### `src/lib.rs`
- `pub mod problems`; re-exports `atomic_systems`, `cc_calculations`, `cc_system`,
  `coupled_chan`, `hilbert_space`, `spin_algebra`, `unit_systems`.

### `src/problems.rs`
- `available_problems()` — registers the three problems below.
- `AvailableProblems` (`HashMap<name, Box<dyn DynProblem>>`) — `insert`, `run(ProblemInput)`
  (dispatch by `problem_name`), `problems()`, `scheme_for(name)` (JSON schema).

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"`
- `DiatomInBFieldBasis { recipe: DiatomRecipe (flattened), projection, l_parity }`.
- `DiatomInBFieldParams` (`Parameters`) — `b_field`, nested `atom_a`/`atom_b: AtomParams`,
  `red_mass`, `pecs`, `scalings`, `spin_orbit`.
- `build`: `CoupledSIDiatomBasis` filtered by homonuclear symmetry (if identical atoms), total
  projection and `l` parity; operators `atom_{a,b}.{hifi,zeeman_e,zeeman_n}`; potentials: one
  `PecPolarizationSpec` per total `S` (masking = projector on `S`) and `spin_rot_coupling`
  (`SpinRotationSpec` with `second_order_so` masking).
- Modifier registries: `diatom_in_b_field_basis_mods` (`l`), `…_params_mods` and
  `…_params_search_mods` (`magnetic_field`, `red_mass`, `pec_scaling`).
- Calculations: `hamiltonian terms`, `levels scan`, `adiabats scan`, `scattering scan`,
  `bound states scan`, `resonances scan`.

### `src/problems/rotor_atom_in_b_field.rs` — `"rotor + atom in B field"`
- `RotorSpinParams` (`a_hifi_{a,b}`, `c_hifi_{a,b}`, `g_e`, `g_n_{a,b}`), `RotorParams`
  (`rot_const`, `rot_distortion`, `spin_{e,n_a,n_b}_rot`), `RotorAtomInBFieldParams`
  (`b_field`, `red_mass`, nested `rotor_spins`, `atom`, `rotor`, `pes`, `scalings`,
  `spin_orbit`). Basis recipe is `TRAMRotorAtomBasisRecipe`.
- `build`: `TRAMRotorAtomBasis` filtered by total projection and `l` parity, grouped by `l`
  (`OrbitalBasisElements::new` with `n_tot.pair.1`); atom, rotor and spin–rotation operators;
  potentials `pes_s_{S}_lambda_{λ}` for each `S` and each λ present in `params.pes` (indexing
  panics if a spin configuration is missing) plus `spin_rot_coupling`.
- Modifier registries: basis (`n_max`, `l_max`, `n_tot`), params and params-search
  (`magnetic_field`, `red_mass`, `pes_scaling`).
- Same six calculations as the diatom problem.

### `src/problems/single_chan.rs` — `"single channel"`
- `SingleChanBasis { l }`, `SingleChanParams { mass, pec: Interactions, pec_scaling }`;
  `build` gives a one-element basis with no operators or potentials — the calculations read the
  PEC from the registry and build a `single_chan::CollisionWFunction` directly.
- Calculations: `pec scan` (`PecValues`, `V(r)` via `−W/2m`), `scattering scan`
  (`SingleChanScattering` → `SValueData { s_value, momentum, s_length, cross_section }`),
  `bound states scan` (a single-channel copy of the coupled-channel bound-state search: mismatch
  of log-derivatives, node counting, Brent/bisection).
- Local types: `ScatteringCalcInput`, `PecValuesInput`, `BoundStateCalcInput`, `BoundMismatch`,
  `WaveFunction`, `SingleBoundary` (`VanishingWkb`, `Set`), `SingleChanPropagator`
  (`JohnsonLogDeriv`, `AiryLogDeriv`), `ScalingMod` + `PecScalingInput` (`pec_scaling`
  modifier).

## Conventions and invariants

- Calculation names (keys of `calculations()`) and modifier names are the user-facing strings in
  input JSON; `schema()` advertises them.
- `Problem::build` must be a pure function of `(basis_recipe, params)`; it is re-run on basis
  changes within a grid with the current registry.
- Problems that use `atomic_systems` potentials get the coupling from `System::coupling()`;
  `single_chan` bypasses `System` apart from the registry.
