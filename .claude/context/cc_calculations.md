<!-- synced: ae37cc2 -->
# cc_calculations

Generic calculation framework over `cc_system::System`: JSON problem input → schema validation →
typed input → calculation, with parameter-dependence grids, parallel execution, and output as
datasets (`cc_dataset`). It provides the concrete calculations (levels, adiabats, Hamiltonian terms, scattering,
bound states, resonances, single channel) and the modifiers that change a system or calc input
between grid points. Problems themselves are defined in `problems/*`. Framework modules sit at
the crate root; each calculation (input/output types, `SingleCalc`, modifier registry) lives in
one file under `calculations/`. The most-used items are re-exported at the root.

**Depends on (internal):** `cc_system`, `coupled_chan`
(`CollisionWMatrix`, `Asymptote`, `SMatrix`, `bound`, propagators via `cc_propagator` re-export),
`atomic_systems` (PEC/PES scaling types, `OrbitalRecipe`), `hilbert_space`, `cc_math_utils` (only tests use
it, though it is a normal dependency), `cc_dataset`,
`unit_systems` · **Used by:** `problems/*` (through `coupled_chan_rs`), `coupled_chan_cli`.

External: `rayon`, `indicatif` (progress bar), `jsonschema` (input validation), `smallvec`,
`serde_json`, `schemars`, `anyhow`.

## Files

### `src/lib.rs`
- Crate doc (framework overview); `InputData` (trait, blanket) — `DeserializeOwned + Clone +
  JsonSchema + Send + Sync`.
- Public modules `calculations`, `dependence`, `grid`, `modifier`, `parameter_schema`, `problem`, `record`; private
  `potential_scalings`, `scan`, `toy` (`cfg(test)`). Root re-exports: the calcs and registries of
  `calculations::*`, `collision_w_matrix`, `Record`, `DependenceCalc`, `SingleCalc`, `GridValue`,
  `ModifierRecipe`, `ModifierRegistry`, `Modify`, `pec_scaling_recipe`, `pes_scaling_recipe`,
  `AvailableProblems`, `Calc`, `Calculations`, `DynCalc`, `DynProblem`, `Inputs`, `Problem`, `ProblemInput`,
  `ProblemInputs`, `TypedProblemInput`, `Scan` (trait and derive), `ScanKind`.

### `src/calculations/standard.rs`
- `standard_calculations::<P>()` — terms, levels, adiabats, scattering, reactive scattering, bound states, resonances as
  `DependenceCalc`s over the modifiers of `P` (searches: `bound_search_mods` plus `energy`).

### `src/problem.rs`
- `ProblemInput` — raw JSON input (`problem_name`, `basis_recipe`, `parameters`, `calculation`,
  `calculation_parameters`, `worker`, `workers`, `replace`, `resume`); `TypedProblemInput<B, P, I>` — deserialized,
  with the raw input (`source`) and `header()` (of the part: `input`, `worker`, `workers`, `code_version`, `units`).
- `Inputs<B, P> { basis, params }` (Copy), `ProblemInputs<P>`.
- `Problem` (trait) — `BasisRecipe`/`Params: InputData + Scan`, `NAME`, `DESCRIPTION`,
  provided `validate(basis, params) -> Result` (called by `run` before the calculation,
  "invalid problem input", and by `DependenceCalc` at every grid point through the `pub(crate)` `validate_inputs::<P>(&mut SystemInputs)`;
  not after changes by a calculation, e.g. bound-state searches), `build(GraphBuilder, ProblemInputs) -> System`,
  provided modifiers `basis_mods<C>`, `params_mods<C>` (`ScanKind::Grid`), `bound_search_mods<C>` (parameters with monotonic phase integrals),
  `levels_mods<C>` — independent of each other, by default the attributes of the fields (the last two of basis and params, private `attribute_mods`); an override starts
  from `<Params>::scan_mods(kind, |i| i.params)` and adds hand-written recipes, see "Modifiers" in its docs; provided `calculations() -> Calculations<Self>`
  (`BTreeMap` name → `Box<dyn DynCalc>`, default `standard_calculations`), provided `system(basis, params)`; provided `channel_fields() -> Option<NameFields>`
  (default `None`), the fields of named channels, only for the published schema; override it together with `SystemBuilder::channel_states`.
- `DynProblem` (trait) — `name`, `schema()`, `run(ProblemInput)`; blanket impl for every
  `P: Problem`.
- `AvailableProblems` (`Default`: empty) — name (sorted) → `Box<dyn DynProblem>`; `insert(impl DynProblem)`, `run`,
  `problems`, `scheme_for`.
- `TypedProblemInput` — public fields, `header()` for a dataset with the problem input.
- `Calc<P>` (trait: `Input`, `subschema`, `schema`, `validate_input`, `run(TypedProblemInput)`) — implemented by `DependenceCalc`;
  outside only for calculations that connect grid points or control their output (`coupled_chan_rs/tests/own_calc.rs`).
  `DynCalc<P>` (blanket over `Calc`, JSON calc parameters).
- Private helpers: `problem_schema` (without unused definitions), `parse_input` (validate with `jsonschema` + deserialize
  basis and params), `validate_calc_parameters`, `unknown_calculation` (sorted names),
  `schema_validate`. `ValidationError`/`ValidationErrors` — readable `path: message` list.
  `push_error` flattens errors of enums and `Option`s (`oneOf`/`anyOf`): those of the variant the value
  was meant to be (`intended_variant`, by `VariantFit`), else a list of the allowed variants. The
  schemas are therefore strict at every level (`schemars(deny_unknown_fields)`, exact unit names);
  this includes the names and values of grid parameters and `dependant` (`src/parameter_schema.rs`). `schema_validate` is `pub(crate)`.

### `src/dependence.rs`
- `SingleCalc<I>` (trait: `Input`, `Data: Record`, `input_schema(&self, generator)` (default: schema of `Input`; overridden by the searches to name their parameters), `validate_input`, `calculate(&mut System<I>, &mut
  Input)`) — the extension point for calculations; its docs have the steps of adding one, up to `Problem::calculations`, and a
  doctest (other docs point there); `DependenceCalc<I, S>` (`new(single, registry)`, panics if a modifier has the name of a
  result column; `Calc<P>` for `I = ProblemInputs<P>`) — writes one part of a `cc_dataset` per run: a
  `Float64` column per grid parameter (atomic units), the record, `error`; a row per result, one of
  nulls for a point without results. Rows are written directly from the calculating threads under a
  mutex. Private `write_part` is generic over the output (tests: `Vec`), `scan` is the grid loop
  (failed results and rejected inputs are printed and counted; an invalid grid value or a failed write stops it), `evaluate`
  copies the system and calc input per point, applies all modifiers, checks the inputs with the `validate` function
  passed down from `run` (only with modifiers; an error is the only result of the point), then calculates; the method `validate`
  rejects a `.jsonl` `save_filepath`. With `ProblemInput::resume`, `run` leaves out the points with a result (`src/resume.rs`), after
  the share of the worker is taken from the full grid (private `points`). With `ProblemInput::replace`, `run` lists the parts present at its start and
  removes them after a run without failures (single worker only).
- Private `Execution { points, parallelism }` (indices of the grid points), `check_failed(n)` (error if any failed).
- `DependenceCalcInput<C>` — `save_filepath` (a directory), flattened `calc`,
  `grid`, `parallelism`.
- `ParallelExecutor<T>` — rayon (per-task clone) or sequential, optional progress bar, stops at the
  first error; `Parallelism` (`Rayon(n)`, `Seq`), `Indicator`, `default_progress_style`.

### `src/record.rs`
- `Record` (trait: `columns() -> Vec<Field>`, `row()`) — a result as one row; the derive (from `cc_derive`) lists the
  fields, with `#[record(quantity = Energy)]` and `#[record(flatten)]` (field is a `Record`). Impls: `Option<T: Record>`
  (nulls), `WaveFunction<f64>` and `WaveFunction<Vec<f64>>` (`distances`, `wave_function`). By hand: `TermsData`,
  `ThresholdsData`, `ScatteringData`, whose columns are calculated.
- `pub use cc_dataset` — the derived code refers to it (as to the crate by `extern crate self as cc_calculations`).
- `ColumnValue` (trait: `data_type`, `array(values)`; provided `field(name)`, `to_row()`) — types that can be a
  column: `f64`, `u32`, `u64`, `String`, `Box<str>`, `c64` (struct `re`, `im`), `Option<T>`, `Vec<T>` (list),
  `Tensor<T, N>` (struct `data`, `shape`; `new(values, shape)`, `From<MatRef>`; shape saved per row).
- `with_quantity(field, Q)` — name of the `PhysQuantity` in the column metadata (`QUANTITY_KEY`), used by the
  Python reader for units.
- `SPLINE_DEGREE_KEY` (`spline_degree`) — metadata of the column `wave_function`: degree of the spline interpolating the values.
- `test_utils` (`cfg(test)`: `record_batch`, `list`, `tensor`, `complex_tensor`, `complex`).

### `src/grid.rs`
- `GridParams` (serde, tag `type`) — `Cartesian`, `Line`, `Linear`, `Log`, `Points`, `Sum`;
  `size`, `names(lookup) -> Vec<ParameterName>` (each once, error on two values of one parameter at a point), `get(index, lookup) -> Result<GridPoint<L::Modifier>>`, `validate_grid(lookup)`
  (creates the modifier of every leaf value; Linear/Log limits must be of the same `ParameterName`);
  generic over `ModifierLookup`. Private `interval`.
- `ParameterName { modifier, part }` — identity of a grid parameter; its `Display`, `pec_scaling[singlet, short_range]` or `magnetic_field`, is the
  column name, which the Python reader splits at `[`.
- `GridPoint<M: ?Sized> { names, numbers, modifiers: SmallVec<Box<M>> }`; `num_linspace`, `num_logspace`.
- `NamedValue` — single-key object `{name: value}` (also in its schema, which the CLI merge uses). Test with a mock lookup.

### `src/resume.rs`
- `pub(crate) CalculatedPoints` — `read(dir, header, columns, parameters)`: points with at least one row without `error` in the parts with the same
  columns and input (except `save_filepath`, `grid`, `parallelism`); `contains(point)` with the relative tolerance 1e-10 of the Python reader (linear search).

### `src/parameter_schema.rs`
- Schemas of named parameters written from a `ModifierRegistry`, so the schema lists exactly the parameters that the run accepts:
  `name_grid_parameters` (grid of a `DependenceCalc`), `name_searched_parameters` (`dependant` of a search), `set_property_type`,
  `remove_unused_definitions`, `definition_name` (name in a `$ref`, also used by the CLI merge).
- `name_channel_fields` — fields of `Problem::channel_fields` in the definition `EntranceName`, or only the variant `prepared` (always kept, any string as the name) without names. Only in
  `DynProblem::schema`: the schema that validates a run (`DynCalc::schema`) leaves the fields open, `ChannelNames::find` reports wrong ones.
- `GridParams` is one shared definition with the structure (the CLI merge reads only this one). The `grid` of a calculation also has to match (`allOf`)
  `GridParameters(n)`: the names and value types at `start`, `end`, `name`/`values` and, recursively, `components`; `null` without modifiers.
- `GridParameters`, `NamedValue`, `RegionParams` get a number per set of parameters; equal ones are shared. Errors found by both schemas of a
  grid are reported once (`schema_validate`).

### `src/modifier.rs`
- `GridModifier` (trait) — `part()`, `as_number() -> Result<Number>`, `set_number(Number) -> Result`.
- `ModifierLookup` (trait) — `Modifier: GridModifier + ?Sized`, `create(name, value) -> Result<Box<_>>`.
- `Modify<I, C>` (trait: `GridModifier` + `apply(&mut SystemInputs<I>, &mut C)`);
  `GridValue` (trait: `to_number`, `set_number`, `part()` (which part of the parameter is set, default `None`), `quantity()` (name, only for `Scalar<Q>`; saved with the grid columns); impls `Scalar<Q>` (au, keeps unit, zero keeps
  unit, nonzero with unresolvable unit → error), `f64`, `u32`/`u64`/`usize`/`i32`/`i64`,
  `OrbitalRecipe` (l, keeps variant)); private `Modifier<V, I, C>` (value + `Arc` apply fn);
  `ModifierRecipe<I, C>` — `new(apply)`, `set_input(select)`, `update_input(select, update)`,
  `set_calc(set)` (value types need `JsonSchema`); `ModifierRegistry<I, C>` (`BTreeMap`) — `new`, `with` (panics on duplicate), `quantity(name)`, `value_schemas(generator)`,
  `extend`; `ModifierLookup` impl (invalid value → "invalid value of {name}").

### `src/scan.rs`
- `Scan: Parameters` (trait and derive) — `scan_mods::<I, C>(ScanKind, inputs: Fn(&I) -> Self::Inputs) -> ModifierRegistry<I, C>`: modifiers that set
  the fields marked `#[parameter(scan(levels, bound_search), name = "…")]`; unmarked fields and those inside `nested` ones are not scannable.
- `ScanKind` — `Grid` (scattering, bound states, resonances; every `scan`), `Levels`, `BoundSearch`.

### `src/potential_scalings.rs`
- `GridValue` for `PecScalingChange`, `PecPolarizationScaling` and `PesPolarizationScaling`
  (number = scaling, part = configuration, type, components without defaults); `pec_scaling_recipe` / `pes_scaling_recipe` (`select` gives the (curves,
  scalings) inputs) — apply `Pec…`/`PesPolarizationScalings::apply`. Tested on a minimal system.

### `src/toy.rs` (`cfg(test)`)
- Toy system (`|l m⟩`, blocked by `l`; asymptotic `rotation`, `mixing`; radial `well` with a
  constant curve; basis build counter); `default_toy()`, `single()` (one state), `THRESHOLD`,
  `system_of_inputs(graph, inputs)` (one channel, no terms, for tests of modifiers), `effective_hamiltonian(toy, r)` (dense reference for `W`/adiabats); `Params::named` gives its channels names.

### `src/calculations.rs`
- `collision_w_matrix(system, energy_au, &Entrance) -> Result` (asymptote from `system.asymptotic()` and the cached `system.asymptotic_states()`, mass
  `system.red_mass()`, coupling cloned; tested against `effective_hamiltonian`);
  `mat_as_nested_vec(MatRef)`.

### `src/calculations/entrance.rs`, `channel_record.rs` (RM-6)
- `Entrance` (untagged: `Index(usize)`, `Name(EntranceName)`), `EntranceName` (tag `type`: `Labels`, `Levels`, maps field → number; or `Prepared { name, relative }`: a prepared state of `cc_system` by any string, `l`, `m_l` optional);
  `index(&AsymptoticStates) -> Result<usize>`. The grid modifier `entrance` is index-only.
- Private `channel_record`: columns `channels` (struct list from `ChannelRow`s; `momentum` only for scattering; `mixed`, null without states; `degeneracy`,
  `label`, `levels` null without names) and `channel_fields` (`channels_type`/`channels_row`, `label_fields`, from `Option<&AsymptoticStates>`).

### `src/calculations/levels.rs`, `adiabats.rs`, `hamiltonian_terms.rs`
- `EnergyLevelsData { energies }` (derived `Record`; adiabats, potential values); `EnergyLevelsCalc` (input `()`) → `ThresholdsData(Arc<AsymptoticStates>)` (`energies`, `channels`, `channel_fields`, `signs_given`).
- `AdiabatsInput { distance, entrance }`, `AdiabatsCalc` (entrance `None` → measured from
  zero), `adiabats_mods` (`distance`).
- `HamiltonianTermsInput { term_name, distance }`, `OperatorData { matrix, coupling }`,
  `HamiltonianTermsCalc` (registration order, unknown term name → error), `TermsData` (ordered;
  columns `names`, `couplings`, `matrices` flat, term after term), `hamiltonian_terms_mods` (`distance`).

### `src/calculations/scattering.rs`
- `ScatteringCalcInput` — `scattering(w_matrix) -> Result<ScatteringData>` propagates outwards from `r_min`; `Err` for
  a locally open channel at `r_min`, `r_min >= r_max`, a closed entrance (`ensure_open_entrance`) or a named but `mixed` one (`ensure_unmixed_entrance`), both also in reactive scattering; `ScatteringCalc`, `scattering_mods` (`energy`, `r_min`,
  `r_max`, `step_scaling`).
- `ScatteringData { s_matrix, total_energy, red_mass, states: Option<Arc<AsymptoticStates>> }`, `names()` — `Record` of both scattering calculations
  (columns `total_energy`, `reduced_mass`, `channels`, `channel_fields`, `signs_given`, `entrance_channel`, `exchange_factor`, `s_matrix`, `s_0_matrix`, `s_00_matrix`,
  `flux_defect`; matrices row-major as re, im pairs).
- `CoupledChanPropagator` (serde) — `JohnsonLogDeriv`, `ManolopoulosLogDeriv`,
  `QuasiAdiabaticLogDeriv`, `AiryLogDeriv`; implements `LogDerivMethod` (delegating to the
  `cc_propagator` `…Method` structs); `transfer_propagator`, `scale_step`.
- `TwoSegmentPropagator` — switches propagator at `segment_change` in either direction.
- `ConstRefStep`/`LinearRefStep` (serde) → `cc_propagator` step strategies; `scale_step`.
  `damp_towards_origin` of `ErrorEstimated` defaults to `true` (scattering on atomic potentials);
  its `scale_step` scales `tolerance` by `scaling³`.
- `Boundary` (serde, with units) — `VanishingWkb` or `Set { value, derivative }`; `condition()`
  → `cc_propagator::BoundaryCondition` in atomic units. Also used by `single_channel`.

### `src/calculations/reactive_scattering.rs` (RM-5)
- Absorbing boundary at `r_min` (Janssen, NH thesis): `ReactiveScatteringCalcInput` (as
  `ScatteringCalcInput` without `boundary`), `reactive_scattering_mods` (+ `entrance`),
  `ReactiveScatteringCalc` → `ScatteringData` with the short-range block `S_0`
  into the locally open channels at `r_min`. Tested against free waves absorbed at `r_min` (closed form) and
  for unitarity of `(S, S_0)`.
- Input `short_range_reflection` (default false) — saves also `S_00` between the channels open at `r_min`
  (`s_00_matrix`; `SMatrix.s_00` in `cc_analysis`), from which any partial absorption follows without a propagation;
  the short-range waves have the phase 0 at `r_min`. Tested by unitarity and symmetry of the full matrix, and
  against propagation from a real log-derivative (total reflection).
- Private `regular_solutions` — Neumann solutions `f'(start) = 0`, `f'(end) = 1` from the
  log-derivative and the product of step connections (`RegularSolutionInit`, a
  `ConnectionWatcher`); copies the segment switch of `TwoSegmentPropagator` (CALC-19).

### `src/calculations/bound_states.rs`
Serde front end of `coupled_chan::bound`; the search and matching live there.
- `BoundStateCalcInput` — energy, `dependant: RegionParams`, radii, `boundaries`, propagators,
  `get_occupations`, flattened `wave_function: WaveFunctionSettings` and `search: BoundSearchSettings`; `setup()` →
  `BoundSetup<CoupledChanPropagator>`.
- `RegionParams { min, max, err }` (`NamedValue`s), `is_compatible()`.
- `bound_region([r_min, r_match, r_max], boundaries)` → `BoundRegion` (atomic units).
- `BoundSearchSettings { node_monotony, node_range, search_method }` — `search(range, tolerance)`
  → `BoundSearch`; `NodeMonotony`, `BoundSearchMethod` (`Brent(max_iter)`, `Bisection`),
  `NodeRangeTarget` convert (`From`) to `StateOrder`, `SearchMethod`, `NodeRange`.
- `locate_states(prepared, mismatch, data)` — lazy iterator over the states, both closures
  sharing one context (`Rc<RefCell>`); an error in `prepared` is the only item.
- `WaveFunctionSettings { get_wave_function, wave_function_tolerance }` (default 1e-6, 0 saves all distances; also in `SingleChanBoundInput`) — `saved_tolerance() -> Result<Option<f64>>`.
- `StateOutputs { occupations, wave_function: Option<f64> }` (tolerance; saved wave function reduced, then normalised) — `of(input) -> Result`, `data(state, wave_function)` →
  `BoundStateData` (calls the wave-function closure only if an output is requested; `None` →
  error).
- `BoundStateData` — `Record` with columns `nodes`, `parameter`, `occupations`, `distances`,
  `wave_function` (flat, all channels of one distance after another).
- `BoundStatesCalc<I> { registry }` (`SingleCalc`); `pub(crate)` `DependantSearch<I, C>`
  (`new(registry, dependant, settings)`, generic over the bound input; search, dependant
  modifier, `|err|`; probes the modifier at the range midpoint); `pub(crate) set_parameter(modifier,
  f64)`; private `Evaluator` setting the dependant and building `W` via `collision_w_matrix`, then
  `locate_states`/`StateOutputs`. Registries `bound_states_mods` (search settings, radii,
  `step_scaling`), `bound_states_search_mods` (`energy`). Tests on the toy with `l_max = 0` in a
  box (`ψ' = 0` at both ends) against analytic levels.

### `src/calculations/resonances.rs`
- `ResonancesInput { scattering_input, bound_input, t_min, t_max, eps, max_iter }`;
  `ResonancesData { parameter_res, a_bg, width, decay_width }`.
- `ResonanceFit { t_min, t_max, eps, max_iter }` (`ResonancesInput::fit()`);
  `refine_resonance(fit, p_bound, p_err, s_length)` — fits `a(p) = a_bg (1 − Δ/(p − p_res))`
  to scattering lengths within `|p_err|` of the bound-state parameter (CALC-13). Unit-tested on
  a model scattering length.
- `ResonancesCalc<I> { bound }` (`SingleCalc`, `refine_resonance` with `ScatteringCalc` for
  `s_length`; untested, CALC-14).

### `src/calculations/single_channel.rs`
Calculations on any one-channel `System<I>`.
- `collision_w_function(system, energy)` → `CollisionWFunction<ChannelPotential>`
  (`Composite<Scaled<DynInteraction>>`, each radial term's curve scaled by masking `(0, 0)`; `l`
  of the channel, `red_mass`; error unless one channel). `SingleChanPropagator` (Johnson / Airy,
  `SingleChanLogDerivMethod`, `scale_step`).
- `PotentialValuesCalc` (`PotentialInput { distance }` → `EnergyLevelsData` with
  `V + l(l+1)/2μr²`), `SingleChanScatteringCalc` (`SingleChanScatteringInput` → `SValueData`),
  `SingleChanBoundStatesCalc<I> { registry }` (`SingleChanBoundInput` with flattened
  `WaveFunctionSettings` and `BoundSearchSettings`, `setup()`; → `SingleChanBoundData { nodes, parameter, wave_function }`, a `Record`;
  private `Evaluator`, uses `DependantSearch`/`set_parameter`).
- Registries `potential_mods`, `single_chan_scattering_mods`, `single_chan_bound_states_mods`
  (energy, radii incl. `r_match`, `step_scaling`), `single_chan_bound_states_search_mods`
  (`energy`). Tested on the toy with one state (constant potential): potential, hard-sphere
  scattering, box states over energy / depth, two-channel error.

## Conventions and invariants

- Doc comments of the input types and their fields are the descriptions in the JSON schemas, shown by editors of input files: write them for the
  user of an input file, then regenerate `example_inputs/schemes` (`scheme` command).
- Modifiers see only `SystemInputs` (inputs, no derived values), so all modifiers of a point are
  applied before anything is recomputed and their order is irrelevant. Each grid point starts
  from the built system (outputs computed once, `System::compute_outputs`) and the input's calc
  parameters; calculations are generic over the system inputs `I`, not the problem.
- All calc inputs are in physical units (`Scalar`) and converted with the global atomic-units
  converter at use (WS-2).
- A problem exposes its calculations as `DependenceCalc<SingleCalc>` with a `ModifierRegistry`
  whose keys are the names allowed in `grid`/`dependant` inputs.
- Node count for bound states = propagator nodes + negative eigenvalues of the log-derivative
  mismatch at `r_match`.
- `W` follows `coupled_chan`: positive eigenvalues = locally open channels.
- Output of every calculation is a dataset (layout under `src/dependence.rs`, `src/record.rs`). A point is
  identified by its parameter values, scanned and in the header, never by an index, so a denser scan or a
  run at another `M` is just another file. Every point is written as soon as it is calculated: don't put
  a buffer in front of the writer.
- The full open-channel `S` and `S_0` are always saved; the exchange factor is a column next to them, cross sections
  and rates are left to `cc_analysis`.
- Distributed runs split the grid by `worker`/`workers` (indices `worker, worker + workers, …`).
  Failed points are printed and written as rows with `error`, the others are calculated, and
  the run returns an error at the end.
