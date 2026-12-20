<!-- synced: 21883f0 -->
# cc_calculations

Generic calculation framework over `cc_system::System`: JSON problem input → schema validation →
typed input → calculation, with parameter-dependence grids, parallel execution, and JSON-lines
output. It provides the concrete calculations (levels, adiabats, Hamiltonian terms, scattering,
bound states, resonances) and the modifiers that change a parameter/basis/calc input between
grid points. Problems themselves are defined in `cc_problems`. The framework on
`cc_system::graph::System` (RM-1) is built in `graph` next to the old one, which goes away in
subtask 6.

**Depends on (internal):** `cc_system` (`System`, registry, `ParamModifications`), `coupled_chan`
(`CollisionWMatrix`, `Asymptote`, `SMatrix`, propagators via `cc_propagator` re-export),
`atomic_systems` (PEC/PES scaling types), `hilbert_space[faer]`, `cc_math_utils`
(`brent_root_method`), `cc_qol_utils` (`DataSaver`, `JsonFormat`, `FileAccess`),
`unit_systems`, `spin_algebra` (declared) · **Used by:** `cc_problems`, `coupled_chan_cli`.

External: `rayon`, `indicatif` (progress bar), `jsonschema` (input validation), `smallvec`,
`serde_json`, `schemars`, `anyhow`.

## Files

### `src/lib.rs`
- `InputData` (trait, blanket) — `DeserializeOwned + Clone + JsonSchema + Send + Sync`.

### `src/problems.rs`
- `ProblemInput` — raw JSON input (`problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, `worker`, `workers`).
- `TypedProblemInput<B, P, I>` — the same, deserialized.
- `Problem` (trait) — `BasisRecipe`, `Params`, `NAME`, `build(basis, params) ->
  HamiltonianSpec`, `calculations()` (name → `Box<dyn DynCalc>`).
- `DynProblem` (trait, blanket for `Problem`) — `name`, `schema()`, `run(ProblemInput)`
  (validates with `jsonschema`, then dispatches).
- `pub(crate)` helpers shared with `graph::GraphProblem`: `problem_schema::<B, P>(name,
  description, calc_subschemas)`, `parse_input::<B, P>` (validate + deserialize basis and
  params), `validate_calc_parameters`, `unknown_calculation` (sorted names).
- `ValidationError`/`ValidationErrors` — readable `path: message` list.
- `mat_as_nested_vec(MatRef)`.

### `src/calculations.rs`
- `Calc` (trait) — top-level calculation: `CalcInput`, `schema`, `validate_input`, `run`.
- `DynCalc<P>` (trait, blanket for `Calc`) — object-safe form taking `Value` calc parameters.
- `SingleCalc` (trait) — one evaluation on a `Modified`: `CalcInput`, `Data`, `calculate`.
- `Modified<'a, P, C>` — mutable view: `system`, `basis`, `params`, `calc_input`.

### `src/calculations/modifications.rs`
- `ModifyParam` (trait) — `prep_modify(&mut Modified) -> ModificationAction`, `modify`,
  `as_number`/`mut_number` (grid value ↔ modifier, atomic units for scalars).
- `ModificationAction` — `BasisChange`, `ParamModify(DynParamModifications)`, `CalcChange`.
- `ModifyRegistry<P, C>` (name → `ModifyParamRecipe`); `modify_recipe!(|v| …)` (exported macro).
- Modifiers: `ScalarParamMod`, `ScalarCalcMod`, `OrbitalRecipeMod`, `NumberCalcMod`,
  `FloatCalcMod`.
- `scalar_from_f64_inplace(&mut Scalar, au_value)` — keeps the scalar's unit (CALC-1).

### `src/potential_scalings.rs`
- `PecPolarizationScalingMod`, `PesPolarizationScalingMod` (`ModifyParam`) — set a PEC/PES
  scaling for one or all spin configurations.

### `src/calculations/dependence.rs`
- `DependenceCalc<C: SingleCalc>` (`Calc`) — runs a `SingleCalc` once or over a `grid`,
  applying modifiers per point; saves `DependenceData { index, parameter, data }`.
- `DependenceCalcInput<C>` — `save_filepath`, `save_option`, flattened `calc`, `grid`,
  `parallelism`.
- `GridParams` (serde, tag `type`) — `Cartesian`, `Line`, `Linear`, `Log`, `Points`, `Sum`;
  `get(index, lookup) -> Result<GridPoint<L::Modifier>>`, `validate_grid(lookup)` (creates the
  modifier of every leaf value; Linear/Log limits must name the same modifier); generic over
  `ModifierLookup`, shared by the old and the graph framework. Private `interval`.
- `GridModifier` (trait) — `as_number() -> Result<Number>`, `set_number(Number) -> Result`;
  forwarding impl for `dyn ModifyParam<P, C>`.
- `ModifierLookup` (trait) — `Modifier: GridModifier + ?Sized`, `create(name, value) -> Result<Box<_>>`;
  impl for `ModifyRegistry` (unknown name → error with sorted names).
- `GridPoint<M: ?Sized> { numbers, modifiers: SmallVec<Box<M>> }`; `num_linspace`, `num_logspace`.
- `ParallelExecutor<T>` — rayon (per-task clone) or sequential, optional progress bar;
  `Parallelism` (`Rayon(n)`, `Seq`), `Indicator`.
- `NamedValue` — single-key object `{name: value}`.

### `src/calculations/levels.rs`
- `EnergyLevelsCalc<P>` — eigenvalues of `System::angular_blocks()`; `EnergyLevelsData`.

### `src/calculations/adiabats.rs`
- `AdiabatsCalc<P> { mass }`, `AdiabatsInput { distance, entrance }` — eigenvalues of
  `−W(r)/2m`; `adiabats_calc_mods()`.

### `src/calculations/hamiltonian_terms.rs`
- `HamiltonianTermsCalc<P>`, `HamiltonianTermsInput { term_name, distance }` — operator
  matrices + factors, or potential maskings + curve values; `OperatorData { pub matrix, pub coupling }` (also used by `graph`).
- `hamiltonian_terms_calc()` — boxed `DependenceCalc` with a `distance` modifier.

### `src/calculations/scattering.rs`
- `ScatteringCalcInput` — `scattering(w_matrix)` propagates outwards from `r_min` (all channels
  closed) and returns `SMatrixData`; `scattering_calc_mods()`.
- `SMatrixData { s_matrix_vec, momenta, entrance_nr, s_length }`.
- `CoupledChanPropagator` (serde) — `JohnsonLogDeriv`, `ManolopoulosLogDeriv`,
  `QuasiAdiabaticLogDeriv`, `AiryLogDeriv`; `get_propagator`, `transfer_propagator`,
  `scale_step`.
- `TwoSegmentPropagator` — switches propagator at `segment_change` in either direction.
- `ConstRefStep`/`LinearRefStep` (serde) → `cc_propagator` step strategies; `scale_step`.
  `damp_towards_origin` of `ErrorEstimated` defaults to `true` (scattering on atomic potentials);
  its `scale_step` scales `tolerance` by `scaling³`.
- `Boundary` — `VanishingWkb` or `Set { value, derivative }`; `get_boundary(r, direction, w)`.
- `ScatteringCalc<P> { mass }` (`SingleCalc`).

### `src/calculations/bound_states.rs`
- `BoundStateCalcInput` — energy, `dependant: RegionParams`, radii, propagators, search and
  output options.
- `bound_states_calc_mods()`, `bound_states_calc_search_mods()`.
- `NodeMonotony`, `BoundSearchMethod` (`Brent(max_iter)`, `Bisection`), `NodeRangeTarget`.
- `BoundStateCalc<P> { mass, registry }` (`SingleCalc`) — brackets states by node count over the
  dependant range and refines the matching root; optional wave function and occupations.
- `BoundMismatch`, `bound_mismatch(w, input, p)`, `BoundStateData`, `WaveFunction`
  (`normalize`, `occupations`); `modify_from_f64`, `modify_to_f64`.

### `src/calculations/resonances.rs`
- `ResonancesCalc<P> { scattering, bound }`, `ResonancesInput` — locates resonances from bound
  states in the dependant parameter, refined by fitting `a(p) = a_bg (1 − Δ/(p − p_res))` to
  scattering lengths; `ResonancesData { parameter_res, a_bg, width, decay_width }`.

### `src/graph.rs` (+ `src/graph/`) — framework on `cc_system::graph::System`
- `graph/problem.rs`: `Inputs<B, P> { basis, params }` (Copy), `ProblemInputs<P>`;
  `Problem` (trait) — `BasisRecipe`/`Params: InputData + GraphParameters`, `NAME`,
  `DESCRIPTION`, `build(GraphBuilder, ProblemInputs) -> System`, `calculations() ->
  &Calculations<Self>` (`BTreeMap` name → `Box<dyn DynCalc>`), provided `system(basis, params)`;
  `Calc<P>` (trait: `Input`, `subschema`, `schema`, `validate_input`, `run(TypedProblemInput)`),
  `DynCalc<P>` (blanket, JSON calc parameters); `GraphProblem<P>(pub P)` — `DynProblem` impl.
- `graph/modifier.rs`: `Modify<I, C>` (trait: `GridModifier` + `apply(&mut SystemInputs<I>, &mut C)`);
  `GridValue` (trait: `to_number`, `set_number`; impls `Scalar<Q>` (au, keeps unit, zero keeps
  unit, nonzero with unresolvable unit → error), `f64`, `u32`/`u64`/`usize`/`i32`/`i64`,
  `OrbitalRecipe` (l, keeps variant)); private `Modifier<V, I, C>` (value + `Arc` apply fn);
  `ModifierRecipe<I, C>` — `new(apply)`, `set_input(select)`, `update_input(select, update)`,
  `set_calc(set)`; `ModifierRegistry<I, C>` (`BTreeMap`) — `new`, `with` (panics on duplicate),
  `extend`; `ModifierLookup` impl (invalid value → "invalid value of {name}").
- `graph/dependence.rs`: `SingleCalc<I>` (trait: `Input`, `Data`, `validate_input`,
  `calculate(&mut System<I>, &mut Input)`); `DependenceCalc<I, S>` (`new(single, registry)`,
  `Calc<P>` for `I = ProblemInputs<P>`; reuses `DependenceCalcInput`/`DependenceData`/
  `ParallelExecutor`); private `evaluate` copies the system and calc input per point, applies
  all modifiers, then calculates.
- `graph/calculations.rs`: `collision_w_matrix(system, energy_au, entrance)` (asymptote from
  `system.asymptotic()`, mass `system.red_mass()`, coupling cloned); `SingleCalc<I>` impls for
  any `I`: `EnergyLevelsCalc` (input `()`), `AdiabatsCalc` (`AdiabatsInput`; entrance `None` →
  measured from zero), `HamiltonianTermsCalc` (`HamiltonianTermsInput`; registration order,
  unknown term name → error), `ScatteringCalc` (`ScatteringCalcInput::scattering`); `TermsData`
  (ordered, serialized as a JSON object in term order); registries `adiabats_mods`
  (`distance`), `hamiltonian_terms_mods` (`distance`), `scattering_mods` (`energy`, `r_min`,
  `r_max`, `step_scaling`). Reuses the old input/data types.
- `graph/toy.rs` (`cfg(test)`): toy system (`|l m⟩`, blocked by `l`; asymptotic `rotation`,
  `mixing`; radial `well` with a constant curve; basis build counter) shared by the graph tests.

## Conventions and invariants

- `graph`: modifiers see only `SystemInputs` (inputs, no derived values), so all modifiers of
  a point are applied before anything is recomputed and their order is irrelevant. Each grid
  point starts from the built system (outputs computed once, `System::compute_outputs`) and the
  input's calc parameters; calculations are generic over the system inputs `I`, not the problem.

- All calc inputs are in physical units (`Scalar`) and converted with the global atomic-units
  converter at use (WS-2).
- A problem exposes most calculations as `DependenceCalc<SingleCalc>` with a `ModifyRegistry`
  whose keys are the names allowed in `grid`/`dependant` inputs.
- Within a grid point modifiers apply basis changes first, then parameter, then calc changes;
  `BasisChange` rebuilds the `System` via `P::build`, reusing the current registry.
- Node count for bound states = propagator nodes + negative eigenvalues of the log-derivative
  mismatch at `r_match`.
- `W` follows `coupled_chan`: positive eigenvalues = locally open channels.
- Output is JSON lines through `DataSaver`; distributed runs split the grid by
  `worker`/`workers` (indices `worker, worker + workers, …`). Per-point errors are printed, not
  returned.
