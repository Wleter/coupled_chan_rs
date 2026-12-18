<!-- synced: 78a3f12 -->
# cc_calculations

Generic calculation framework over `cc_system::System`: JSON problem input → schema validation →
typed input → calculation, with parameter-dependence grids, parallel execution, and JSON-lines
output. It provides the concrete calculations (levels, adiabats, Hamiltonian terms, scattering,
bound states, resonances) and the modifiers that change a parameter/basis/calc input between
grid points. Problems themselves are defined in `cc_problems`.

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
  `get(index, registry) -> GridPoint`, `validate_grid`.
- `GridPoint { numbers, modifiers }`; `num_linspace`, `num_logspace`.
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
  matrices + factors, or potential maskings + curve values; `OperatorData`.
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

## Conventions and invariants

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
