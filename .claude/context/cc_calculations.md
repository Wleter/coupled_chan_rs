<!-- synced: ee97779 -->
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
- `ProblemInput` — raw JSON input: `problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters` (all `Value`), `worker`, `workers`.
- `TypedProblemInput<B, P, I>` — the same, deserialized (crate-private fields).
- `Problem` (trait) — `BasisRecipe`, `Params: Parameters`, `NAME`, `DESCRIPTION`,
  `build(basis, params) -> HamiltonianSpec`, `calculations() -> &HashMap<name, Box<dyn DynCalc>>`.
- `DynProblem` (trait, blanket for `Problem`) — `name`, `schema()` (full input schema with
  `if/then` per calculation), `run(ProblemInput)` (validates basis/params/calc parameters with
  `jsonschema`, then dispatches).
- `ValidationError`/`ValidationErrors` — readable `path: message` list. `oneOf`/`anyOf` errors are
  skipped (serde reports them instead).
- `mat_as_nested_vec(MatRef)`.

### `src/calculations.rs`
- `Calc` (trait) — top-level calculation: `CalcInput`, `name`, `subschema`, `schema`,
  `validate_input`, `run(TypedProblemInput, &P)`.
- `DynCalc<P>` (trait, blanket for `Calc`) — object-safe form taking `Value` calc parameters.
- `SingleCalc` (trait) — one evaluation on a `Modified`: `CalcInput`, `Data: Serialize`,
  `validate_input`, `calculate(&mut Modified, &P) -> IntoIterator<Item = Result<Data>>`.
- `Modified<'a, P, C>` — mutable view: `system`, `basis`, `params`, `calc_input`.

### `src/calculations/modifications.rs`
- `ModifyParam` (trait) — `prep_modify(&mut Modified) -> ModificationAction`, provided
  `modify` (apply now; `BasisChange` rebuilds the `System` keeping the registry), `as_number`,
  `mut_number` (grid value ↔ modifier, in atomic units for scalars).
- `ModificationAction` — `BasisChange`, `ParamModify(DynParamModifications)`, `CalcChange`.
- `ModifyRegistry<P, C>` (name → `ModifyParamRecipe`), `from([...])`, `extend`;
  `ModifyParamRecipe` (boxed `Fn(Value) -> Box<dyn ModifyParam>`); `modify_recipe!(|v| …)`
  (exported macro; deserializes `v` with `from_value`, which panics on error).
- Modifiers: `ScalarParamMod` (registry scalar), `ScalarCalcMod` (calc-input scalar),
  `OrbitalRecipeMod` (basis `l`), `NumberCalcMod` (integer basis field), `FloatCalcMod`.
- `scalar_from_f64_inplace(&mut Scalar, au_value)` — keeps the scalar's unit.

### `src/potential_scalings.rs`
- `PecPolarizationScalingMod`, `PesPolarizationScalingMod` (`ModifyParam`) — set a PEC/PES
  scaling for one spin configuration or for all configurations present in the PEC/PES
  parameter; reported as a change of the scalings parameter.

### `src/calculations/dependence.rs`
- `DependenceCalc<C: SingleCalc>` (`Calc`) — wraps a `SingleCalc` with a `ModifyRegistry`.
  Input `DependenceCalcInput<C>`: `save_filepath`, `save_option` (default append), flattened
  `calc`, optional `grid`, `parallelism`. Without a grid it runs once; with a grid each worker
  takes indices `worker, worker + workers, …`, applies the modifiers (basis changes first, then
  parameter changes, then calc changes) on a cloned input, runs the calculation and saves
  `DependenceData { index, parameter, data }`. Per-point errors are printed, not returned.
- `GridParams` (serde, tag `type`) — `Cartesian`, `Line` (zip, equal sizes), `Linear`, `Log`,
  `Points`, `Sum` (concatenation); `size`, `get(index, registry) -> GridPoint`,
  `validate_grid`.
- `GridPoint { numbers, modifiers }`; `num_linspace`, `num_logspace` (float or integer
  `Number`s).
- `ParallelExecutor<T>` — clones `T` per rayon task (`for_each_with`) or runs sequentially;
  optional progress bar. `Parallelism` (`Rayon(n)` default all threads, `Seq`), `Indicator`.
- `NamedValue` — single-key object `{name: value}` (custom `Deserialize`/schema).

### `src/calculations/levels.rs`
- `EnergyLevelsCalc<P>` — eigenvalues of `System::angular_blocks()`; `EnergyLevelsData(Vec)`.

### `src/calculations/adiabats.rs`
- `AdiabatsCalc<P> { mass }`, `AdiabatsInput { distance, entrance }` — eigenvalues of
  `−W(r)/2m` (energy zero unless `entrance` is given); `adiabats_calc_mods()` (`distance`).

### `src/calculations/hamiltonian_terms.rs`
- `HamiltonianTermsCalc<P>`, `HamiltonianTermsInput { term_name, distance }` — returns operator
  matrices + factors, or (with `distance`) potential maskings + curve values; `OperatorData`.
- `hamiltonian_terms_calc()` — boxed `DependenceCalc` with a `distance` modifier.

### `src/calculations/scattering.rs`
- `ScatteringCalcInput { entrance, energy, boundary, r_min, r_max, propagator }` —
  `scattering(w_matrix)` asserts all channels are closed at `r_min`, propagates outwards and
  returns `SMatrixData` (from `SMatrix::from_log_deriv`). `scattering_calc_mods()` (`energy`,
  `r_min`, `r_max`, `step_scaling`).
- `SMatrixData { s_matrix_vec, momenta, entrance_nr, s_length }`.
- `CoupledChanPropagator` (serde) — `JohnsonLogDeriv`, `ManolopoulosLogDeriv`,
  `QuasiAdiabaticLogDeriv` (`ConstRefStep`), `AiryLogDeriv` (`LinearRefStep`);
  `get_propagator`, `transfer_propagator` (continue from a solution + nodes), `scale_step`.
- `TwoSegmentPropagator { propagator, segment_change, long_range_propagator }` — switches
  propagator at `segment_change` in either direction.
- `ConstRefStep`/`LinearRefStep` (serde) → `cc_propagator` step strategies; `scale_step`
  (`LocalWavelength` divides `wave_ratio`; `ErrorEstimated` scales `tolerance` by
  `s^change_power`).
- `Boundary` — `VanishingWkb` (value `1`, derivative `±U √max(W,0) Uᵀ`) or `Set { value,
  derivative }` (times identity); `get_boundary(r, direction, w)`.
- `ScatteringCalc<P> { mass }` (`SingleCalc`).

### `src/calculations/bound_states.rs`
- `BoundStateCalcInput` — `entrance`, `energy`, `dependant: RegionParams` (min/max/err of one
  modifier), `boundaries`, `r_min`/`r_match`/`r_max`, `propagator`, `propagator_in`,
  `get_occupations`, `get_wave_function`, `node_monotony`, `node_range`, `search_method`.
- `bound_states_calc_mods()`, `bound_states_calc_search_mods()`.
- `NodeMonotony` (`Increasing`/`Decreasing`), `BoundSearchMethod` (`Brent(max_iter)` default
  30, `Bisection`), `NodeRangeTarget` (`Range`, `BottomRange`, `TopRange`).
- `BoundStateCalc<P> { mass, registry }` (`SingleCalc`) — counts nodes (propagator nodes +
  negative eigenvalues of the log-derivative mismatch at `r_match`) at both ends of the
  dependant range, then for each node count brackets the state (bisection on node count, sharing
  brackets between states) and refines the matching eigenvalue root with `brent_root_method`
  or bisection. Optionally reconstructs the wave function (`WaveStorage`) and occupations.
- `BoundMismatch`, `bound_mismatch(w, input, p)`, `BoundStateData`, `WaveFunction`
  (`normalize`, `occupations` by trapezoid rule); `modify_from_f64`, `modify_to_f64`.

### `src/calculations/resonances.rs`
- `ResonancesCalc<P> { scattering, bound }`, `ResonancesInput { scattering_input,
  bound_input, t_min, t_max, eps, max_iter }` — finds bound states in the dependant parameter,
  then fits `a(p) = a_bg (1 − Δ/(p − p_res))` to three scattering-length evaluations and
  iterates until the points sit at `t_min…2t_min`/`t_max…2t_max` widths from `p_res`.
  `ResonancesData { parameter_res, a_bg, width, decay_width }`. Falls back to the bound-state
  estimate when the fit leaves `±50·p_err`.

## Conventions and invariants

- All calc inputs are in physical units (`Scalar`) and converted with the global atomic-units
  converter at use.
- A problem exposes most calculations as `DependenceCalc<SingleCalc>` with a `ModifyRegistry`
  whose keys are the names allowed in `grid`/`dependant` inputs.
- Within a grid point, `ModificationAction::BasisChange` rebuilds the `System` from
  `P::build(basis, params)`, reusing the current registry.
- `W` follows `coupled_chan`: positive eigenvalues = locally open channels.
- Output is JSON lines through `DataSaver`; distributed runs split the grid by
  `worker`/`workers`.
