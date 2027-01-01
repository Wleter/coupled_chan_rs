<!-- synced: e0eb19d -->
# problems (`problems/*`)

Concrete problems run by the CLI, each a workspace member of its own, written like a crate outside the workspace: `src/lib.rs`
implements `cc_calculations::Problem` (input types, system construction from `atomic_systems` building blocks, and a name →
calculation map with allowed grid modifiers) for a unit struct. `coupled_chan_cli::available_problems` registers them, each
behind the feature with the name of its crate.

**Depends on (internal):** `coupled_chan_rs` only; dev: `cc_math_utils` (custom, diatom, shielding), external `arrow-ipc` (diatom) · **Used by:** `coupled_chan_cli`
(optional dependencies).

## Crates

### `problems/diatom_in_b_field` — `"diatom in B field"`
- `DiatomInBFieldBasis` (flattened `DiatomRecipe` and `StateSelection`),
  `DiatomInBFieldParams` (`b_field`, nested `AtomParams` ×2, `red_mass`, `pecs`, `scalings`,
  `spin_spin: bool` (default false: no `−α²/r³`), `spin_orbit`) — both `Parameters`.
- Modifiers: basis `l`; params `magnetic_field`, `pec_scaling`, `red_mass`; search
  all three; levels `magnetic_field`.
- `validate` — a curve for every total electronic spin, equal `AtomParams` of identical atoms (errors, not panics).
- `tests/atom_scans.rs` — a problem of the test only, with levels scans over `atom_a.a_hifi` and `atom_b.a_hifi`: results equal to single runs, an error
  in the rows where identical atoms differ. The problem itself does not offer them (4e-2 of `plans/problem_api.md`).
- Channels are named (`cc_system::named_channels` with `CoupledSIDiatom::transformation`, which has a node of its own that does not depend on the field, see SPIN-2); `degeneracy` `2l + 1` without `spin_spin`, `spin_orbit` and with `m_l = 0` only.
- `build` — nodes: `CoupledSIDiatom` space (from the recipe), basis (identical-atom symmetry if
  homonuclear, projection, `l` parity; blocked by `l`), channels, reduced mass; asymptotic terms
  `atom_{a,b}.{hifi,zeeman_e,zeeman_n}`; radial terms per `S` named `"{S}"` (`radial_family`
  over the total spins) and optional `spin_rot_coupling` (`spin_spin_term`).

### `problems/rotor_atom_in_b_field` — `"rotor + atom in B field"`
- `RotorAtomInBFieldBasis` (flattened `RotorAtomRecipe` and `StateSelection`);
  `RotorSpinParams`, `RotorParams` (nested, `Parameters`), `RotorAtomInBFieldParams`
  (`b_field`, `red_mass`, `rotor_spins`, `atom`, `rotor`, `pes`, `scalings`, `spin_spin`, `spin_orbit`).
- Modifiers: basis `n_max`, `l_max`, `n_tot` (keeps the `TotalRotationRecipe` kind);
  params `magnetic_field`, `pes_scaling`, `red_mass`; search all three;
  levels `magnetic_field`.
- `validate` — a surface for every total electronic spin of rotor and atom.
- `build` — `RotorAtom` space, basis (projection, `l` parity; blocked by `l`); 15 asymptotic
  terms of a `HamiltonianBuilder` (`atom.*`, `rotor_energy`, `rotor_energy_distortion`, `rotor.hifi_a/b`,
  `rotor.zeeman_e`, `rotor.zeeman_n_a/b`, `rotor.aniso_hifi_a/b`, `rotor.e_rot`,
  `rotor.n_a/b_rot`); radial `pes_s_{S}_lambda_{λ}`
  (`radial_family` over the `(S, λ)` list node, λ ascending) and
  optional `spin_rot_coupling`.

### `problems/molecule_shielding`, `src/static.rs` — `"molecule shielding"`
- `src/lib.rs`: modules `r#static` (`static` is a keyword; its items are re-exported at the root) and `microwave`, and the private functions shared by both:
  `monomer_hamiltonian`, `pair_terms(builder, pair, …)` (`rotor_energy`, `stark`, `dipole_dipole`), `long_range_term`.
- Two identical spin-free polar molecules in a static electric field (Mukherjee et al.,
  PRR 5, 033097 (2023)). `MoleculeShieldingBasis` (one `rotor: RotorRecipe` for both, `#[serde(flatten)]`: its fields at the top level of the basis, `n_max` of the
  dressing, `n_tilde_max_p: Option<u32>` (absent: all `ñ ≤ n_max`), `n_tilde_max_q: Option<u32>` (Van Vleck `Q`, absent: no term), `l: OrbitalRecipe`, flattened `StateSelection`);
  `MoleculeShieldingParams` (`electric_field`, `red_mass`, `rot_const`, `dipole`,
  `long_range: Option<Interactions>`).
- Modifiers: basis `l`, `n_max`, `n_tilde_max_p`, `n_tilde_max_q` (both set `Some`); params `electric_field`, `red_mass`;
  search both; levels `electric_field`.
- `build` — undressed `RotorRotor` → `DressedRotorRotor` (dressed up to `max(ñ_max_p, ñ_max_q)`) →
  symmetrised `Basis<u32>` blocked by `l` → `Channels::of_basis`.
- Channels are named (`builder.channel_states` from `DressedRotorRotor::channel_states`).
- Channels (`P`) have both `ñ ≤ ñ_max_p`; `Q` is the rest, with the same projection, parity and `l`.
- Asymptotic terms `rotor_energy`, `stark`; radial `dipole_dipole` (curve `μ²/r³`), optional `long_range`
  (identity masking), and `van_vleck` (curve `μ⁴/r⁶`) if `ñ_max_q` is given.
- `van_vleck` uses `van_vleck_in_eigenbases` with sums of dressed monomer energies (no dense `H_Q`); zero
  for empty `Q`, panics on P–Q degeneracy (e.g. zero field with `ñ_max_p ≥ 2`).
- Private helpers: `symmetrised_basis`, `larger_n_tilde`, `pair_energies`.

### `problems/molecule_shielding`, `src/microwave.rs` — `"microwave shielding"` (RM-18)
- The same molecules in microwave fields near `n = 0 → 1`, optionally in a static field. `MicrowaveShieldingBasis` (as above with `n_tilde_max`, and `photons_max`,
  `photon_exchange`, `kept_energies: Option<Vec<i32>>`: truncation by the field-free energy in units of `B`, not scanned), `MicrowaveShieldingParams` (as above and `microwaves: BTreeMap<FieldPolarization, Microwave { rabi_frequency, detuning, ellipticity }>`).
- `projection` is `ℳ`, with the photons; `projection_parity: Parity` (default all) for elliptical fields. Channels have no names, except the prepared state `shielded` (entrance `{ type: "prepared", name: "shielded" }`).
- Private `DressedPair { pair, fields, photons_max }` — structure: `RotorRotor`, then a photon factor for each field; `allows_photons`, `photon_projection`, `field_free_energy`.
- Asymptotic terms `photons_{pol}` (factor: transition in the static field + detuning) and `microwave_{pol}` (factor `Ω`), in a list node, as the number of
  fields depends on the input; their matrices are in a node that depends on the ellipticities, not on `Ω` and the detuning.
- `src/microwave/shielded.rs` (private) — the state `shielded`, both molecules in the upper dressed state: `near_resonant_states` of one molecule (`|0̃ 0⟩`; `|1̃ m⟩` with
  a photon absorbed from a field of this `|m|`), `UpperState::new` (highest eigenstate there), `shielded_pairs` (product for every even `l` and `m_l`, as
  `PreparedStates`). Not given with nonzero spins.
- Modifiers: basis `l`, `n_max`, `photons_max`, `photon_exchange`; params and search `electric_field`, `red_mass`; params and levels also `rabi_frequency`,
  `detuning`, `ellipticity` (`FieldChange { field, value }`, column `detuning[sigma_plus]`; panics for a missing field).
- `validate` — `n_max ≥ 1`, `kept_energies` with 0, at least one field, no equal frequencies, ellipticity only of circular fields, up to 45° and without a fixed `projection`.

### `problems/custom_problem` — `"custom"`, `"custom single l"` (RM-15)
- System given by its matrices: `CustomBasis { blocks: [ChannelBlock { l, size }] }`, `CustomParams { red_mass, factors, hamiltonian, interactions, scalings }`.
- `src/input.rs` — input types and their conversions, which are also the checks: `channels(blocks)`, `HamiltonianTerm::{angular_blocks, factor}`
  (`unit` of energy times the plain numbers `factors`), `InteractionTerm::masking` (transposed blocks filled in), `MatrixInput` (rows or `diagonal`).
  Shared by both problems: `Factors`, `Scalings`, `Named`, `energy_factor`, `scaled_curve`, `ensure_unique`, `ensure_scalings`, `validated`.
- `validate` runs the conversions and adds the names; `build` runs them again through `validated` (panics with the same error).
- `build` — `SystemBuilder` with term lists; matrices in nodes apart from factors and scalings. No channel names.
- `src/scans.rs` — modifiers by name, which panic for an unknown one: `factor` (`FactorChange { name, value }`, column `factor[b_field]`),
  `potential_scaling` (`PotentialScalingChange { interaction, scaling, scaling_type }`). Params and search: both and `red_mass`; levels: `factor`.
- `src/single_l.rs` — `CustomSingleLProblem`: matrices that are the same for every `l` (basis `{ l, size }`, `matrix` in terms), basis modifier `l`.
  Diagonalised once for all `l` (`signed_eigenvectors`), channels named `l`, `state`, `degeneracy` `2l + 1`, `signs_given`.

### `problems/single_channel_problem` — `"single channel"`
- Not named `single_chan`, which is the library crate; the items are `SingleChan*`.
- `SingleChanBasis { l }`, `SingleChanParams { mass, pec, pec_scaling }` — `Parameters`.
- `build` — one channel `|l⟩` (one-factor space), reduced mass `mass`, radial term `pec`
  (masking `[[1]]`, `pec.scaled_interactions(pec_scaling)`).
- Calculations from `cc_calculations::calculations::single_channel`: `pec scan` (`distance`),
  `scattering scan`, `bound states scan` (grid: basis + params + calc mods; search:
  `bound_search_mods` + `energy`). `basis_mods` (`l`); `params_mods` and `bound_search_mods` (`mass`, `pec_scaling` as
  `PecScalingChange` via `update_input`).

## Conventions and invariants

- No dependency on `cc_system` or `cc_calculations`, not even as a dev-dependency: the derives would find it before the facade.
- Modifiers that set a field come from `#[parameter(scan…)]` on it (`b_field` is named `magnetic_field`); only scalings and changes of a part of a recipe or
  of an `Option` are written by hand, in overrides that start from `scan_mods` (from an empty registry where no field has `scan`: basis of diatom, rotor + atom). `pec_scaling`/`pes_scaling` are private functions used by `params_mods` and `bound_search_mods`.
- Calculation and modifier names are the user-facing strings in input JSON; `schema()`
  advertises them.
- All problems are graph `Problem`s implemented for unit structs, the multi-channel ones built with `cc_system::HamiltonianBuilder`: they build once; changes go through inputs.
