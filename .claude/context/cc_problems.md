<!-- synced: f2c535c -->
# cc_problems

Concrete problem definitions run by the CLI: each implements `cc_calculations::Problem`
(input types, system construction from `atomic_systems` building blocks, and a name →
calculation map with allowed grid modifiers). Re-exports the crates a problem user needs.

**Depends on (internal):** `cc_calculations`, `atomic_systems`, `cc_system`, `coupled_chan`,
`hilbert_space`, `spin_algebra`, `unit_systems`; dev: `cc_math_utils` ·
**Used by:** `coupled_chan_cli`.

## Files

### `src/lib.rs`
- `pub mod problems`; re-exports `atomic_systems`, `cc_calculations`, `cc_system`, `coupled_chan`, `hilbert_space`, `spin_algebra`, `unit_systems`.

### `src/problems.rs`
- `available_problems()` — registers the four problems below (`DynProblem` via the blanket
  impl).
- `AvailableProblems` — name → `Box<dyn DynProblem>`; `insert(impl DynProblem)`, `run`,
  `problems`, `scheme_for`.

### `src/problems/common.rs` — shared by the graph problems
- `ScanProblem: Problem` (trait) — `basis_mods<C>`, `params_mods<C>`, `bound_search_mods<C>`
  (parameters with monotonic phase integrals; bound states and resonances search over them plus
  `energy`), `levels_mods<C>`; `scan_calculations::<P>()` — the calculations (terms, levels,
  adiabats, scattering, reactive scattering, bound states, resonances) from them, all
  `DependenceCalc`s.
- Public helpers (for problems outside the workspace too; final home: PRB-3): `au`,
  `au_node(graph, input)`, `zeeman_node(graph, b, g)`, `Structure<S>` =
  `(Arc<FactorSpace>, S)`, `operator_term(builder, name, factor, (structure, basis), op)` (blocks
  node + asymptotic term), `register_atom(builder, nodes, prefix, (AtomParamsInputs, b_field),
  (hifi, zeeman_e, zeeman_n))`, `spin_spin_term(builder, nodes, (spin_spin, spin_orbit), op)` (optional radial term
  `spin_rot_coupling`; returns the node of whether it is included),
  `atom_eigenstates_node(graph, recipe, params, b_field)`.

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"`
- `DiatomInBFieldBasis` (flattened `DiatomRecipe`, `projection`, `l_parity`),
  `DiatomInBFieldParams` (`b_field`, nested `AtomParams` ×2, `red_mass`, `pecs`, `scalings`,
  `spin_spin: bool` (default false: no `−α²/r³`), `spin_orbit`) — both `Parameters`.
- `ScanProblem` impl: basis `l`; params `magnetic_field`, `pec_scaling`, `red_mass`; search
  all three; levels `magnetic_field`.
- `validate` — a curve for every total electronic spin, equal `AtomParams` of identical atoms (errors, not panics).
- Channels are named (`CoupledSIDiatom::channel_states`); `degeneracy` `2l + 1` without `spin_spin`, `spin_orbit` and with `m_l = 0` only.
- `build` — nodes: `CoupledSIDiatom` space (from the recipe), basis (identical-atom symmetry if
  homonuclear, projection, `l` parity; blocked by `l`), channels, reduced mass; asymptotic terms
  `atom_{a,b}.{hifi,zeeman_e,zeeman_n}`; radial terms per `S` named `"{S}"` (projector maskings
  and scaled curves in separate nodes, zipped) and optional `spin_rot_coupling` (`spin_spin_term`).

### `src/problems/rotor_atom_in_b_field.rs` — `"rotor + atom in B field"`
- `RotorAtomInBFieldBasis` (flattened `RotorAtomRecipe`, `projection`, `l_parity`);
  `RotorSpinParams`, `RotorParams` (nested, `Parameters`), `RotorAtomInBFieldParams`
  (`b_field`, `red_mass`, `rotor_spins`, `atom`, `rotor`, `pes`, `scalings`, `spin_spin`, `spin_orbit`).
- `ScanProblem` impl: basis `n_max`, `l_max`, `n_tot` (keeps the `TotalRotationRecipe` kind);
  params `magnetic_field`, `pes_scaling`, `red_mass`; search all three;
  levels `magnetic_field`.
- `validate` — a surface for every total electronic spin of rotor and atom.
- `build` — `RotorAtom` space, basis (projection, `l` parity; blocked by `l`); 15 asymptotic
  terms (`atom.*`, `rotor_energy`, `rotor_energy_distortion`, `rotor.hifi_a/b`,
  `rotor.zeeman_e`, `rotor.zeeman_n_a/b`, `rotor.aniso_hifi_a/b`, `rotor.e_rot`,
  `rotor.n_a/b_rot`; private `constant_term`/`zeeman_term`); radial `pes_s_{S}_lambda_{λ}`
  (`(S, λ)` list node, λ ascending; maskings and scaled components zipped) and
  optional `spin_rot_coupling`.

### `src/problems/molecule_shielding.rs` — `"molecule shielding"`
- Two identical spin-free polar molecules in a static electric field (Mukherjee et al.,
  PRR 5, 033097 (2023)). `MoleculeShieldingBasis` (one `rotor: RotorRecipe` for both, `#[serde(flatten)]`: its fields at the top level of the basis, `n_max` of the
  dressing, `n_tilde_max_p: Option<u32>` (absent: all `ñ ≤ n_max`), `n_tilde_max_q: Option<u32>` (Van Vleck `Q`, absent: no term), `l: OrbitalRecipe`, `projection`, `l_parity`);
  `MoleculeShieldingParams` (`electric_field`, `red_mass`, `rot_const`, `dipole`,
  `long_range: Option<Interactions>`).
- `ScanProblem` impl: basis `l`, `n_max`, `n_tilde_max_p`, `n_tilde_max_q` (both set `Some`); params `electric_field`, `red_mass`;
  search both; levels `electric_field`.
- `build` — undressed `RotorRotor` → `DressedRotorRotor` (dressed up to `max(ñ_max_p, ñ_max_q)`) →
  symmetrised `TransformedBasis<u32, Symmetrised>` blocked by `l` → `Channels::of_transformed`.
- Channels are named (`builder.channel_states` from `DressedRotorRotor::channel_states`).
- Channels (`P`) have both `ñ ≤ ñ_max_p`; `Q` is the rest, with the same projection, parity and `l`.
- Asymptotic terms `rotor_energy`, `stark`; radial `dipole_dipole` (curve `μ²/r³`), optional `long_range`
  (identity masking), and `van_vleck` (curve `μ⁴/r⁶`) if `ñ_max_q` is given.
- `van_vleck` uses `van_vleck_in_eigenbases` with sums of dressed monomer energies (no dense `H_Q`); zero
  for empty `Q`, panics on P–Q degeneracy (e.g. zero field with `ñ_max_p ≥ 2`).
- Private helpers: `monomer_hamiltonian`, `dressed_term`, `symmetrised_basis`, `larger_n_tilde`, `pair_energies`.

### `src/problems/single_chan.rs` — `"single channel"`
- `SingleChanBasis { l }`, `SingleChanParams { mass, pec, pec_scaling }` — `Parameters`.
- `build` — one channel `|l⟩` (one-factor space), reduced mass `mass`, radial term `pec`
  (masking `[[1]]`, `pec.scaled_interactions(pec_scaling)`).
- Calculations from `cc_calculations::calculations::single_channel`: `pec scan` (`distance`),
  `scattering scan`, `bound states scan` (grid: basis + params + calc mods; search: params +
  `energy`). Private `basis_mods` (`l`), `params_mods` (`mass`, `pec_scaling` as
  `PecScalingChange` via `update_input`).

## Conventions and invariants

- Calculation and modifier names are the user-facing strings in input JSON; `schema()`
  advertises them.
- All problems are graph `Problem`s: they build once; changes go through inputs.
