<!-- synced: b1b3558 -->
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
  adiabats, scattering, reactive scattering, bound states, resonances) from them; both scattering scans
  are `DatasetCalc`s, the others `DependenceCalc`s.
- Public helpers (for problems outside the workspace too; final home: PRB-3): `au`,
  `au_node(graph, input)`, `zeeman_node(graph, b, g)`, `Structure<S>` =
  `(Arc<FactorSpace>, S)`, `operator_term(builder, name, factor, (structure, basis), op)` (blocks
  node + asymptotic term), `register_atom(builder, nodes, prefix, (AtomParamsInputs, b_field),
  (hifi, zeeman_e, zeeman_n))`.

### `src/problems/diatom_in_b_field.rs` — `"diatom in B field"` (graph `Problem`, RM-1 6b)
- `DiatomInBFieldBasis` (flattened `DiatomRecipe`, `projection`, `l_parity`),
  `DiatomInBFieldParams` (`b_field`, nested `AtomParams` ×2, `red_mass`, `pecs`, `scalings`,
  `spin_orbit`) — both `Parameters`, same JSON as before.
- `ScanProblem` impl: basis `l`; params `magnetic_field`, `pec_scaling`, `red_mass`; search
  all three; levels `magnetic_field`.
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
  `RotorSpinParams`, `RotorParams` (nested, `Parameters`), `RotorAtomInBFieldParams`
  (`b_field`, `red_mass`, `rotor_spins`, `atom`, `rotor`, `pes`, `scalings`, `spin_orbit`); same
  JSON as before.
- `ScanProblem` impl: basis `n_max`, `l_max`, `n_tot` (keeps the `TotalRotationRecipe` kind);
  params `magnetic_field`, `pes_scaling`, `red_mass`; search all three;
  levels `magnetic_field`.
- `validate` — a surface for every total electronic spin of rotor and atom.
- `build` — `RotorAtom` space, basis (projection, `l` parity; blocked by `l`); 15 asymptotic
  terms with the old names (`atom.*`, `rotor_energy`, `rotor_energy_distortion`, `rotor.hifi_a/b`,
  `rotor.zeeman_e`, `rotor.zeeman_n_a/b`, `rotor.aniso_hifi_a/b`, `rotor.e_rot`,
  `rotor.n_a/b_rot`; private `constant_term`/`zeeman_term`); radial `pes_s_{S}_lambda_{λ}`
  (`(S, λ)` list node, λ ascending; maskings and scaled components zipped) and
  `spin_rot_coupling`.
- Tests: `validate`, system layout and the `l_max` modifier.

### `src/problems/molecule_shielding.rs` — `"molecule shielding"` (graph, RM-1 7e)
- Two identical spin-free polar molecules in a static electric field (Mukherjee, Frye, Hutson
  PRR 2023). `MoleculeShieldingBasis` (one `rotor: RotorRecipe` for both, `#[serde(flatten)]`: its fields at the top level of the basis, `n_max` of the
  dressing, `n_tilde_max_p: Option<u32>` (absent: all `ñ ≤ n_max`), `n_tilde_max_q: Option<u32>` (Van Vleck `Q`, absent: no term), `l: OrbitalRecipe`, `projection`, `l_parity`);
  `MoleculeShieldingParams` (`electric_field`, `red_mass`, `rot_const`, `dipole`,
  `long_range: Option<Interactions>`).
- `ScanProblem` impl: basis `l`, `n_max`, `n_tilde_max_p`, `n_tilde_max_q` (both set `Some`); params `electric_field`, `red_mass`;
  search both; levels `electric_field`.
- `build` — nodes: undressed `RotorRotor` structure, factors `B` and `μF`, `DressedRotorRotor`
  (private `monomer_hamiltonian` = `B n² − μF cos θ`, rotor `b` shares `a`'s transform),
  channel basis = `symmetrised_states` of the selected dressed states as a
  `TransformedBasis<u32, Symmetrised>` blocked by `l`, `Channels::of_transformed`; asymptotic
  `rotor_energy`, `stark` (private `dressed_term`: operator of the undressed pair →
  `DressedRotorRotor::operator` → transformed blocks); radial `dipole_dipole` (dressed
  `RotorRotor::dipole_dipole`, curve `μ²/r³`) and optional `long_range` (identity masking).
  Dressing cut `max(ñ_max_p, ñ_max_q)`; channels = states with both `ñ ≤ ñ_max_p`, `Q` = the rest
  (same projection/parity/`l`, symmetrised; private `symmetrised_basis(dressed, projection, l_parity,
  filter)`, `larger_n_tilde`); radial `van_vleck` (if `ñ_max_q` given): masking
  `hilbert_space::perturbation::van_vleck_in_eigenbases(ε_P, ε_Q, A_PQ)`, `ε` from private `pair_energies`
  (sum of the dressed monomer energies, diagonal of `factor_matrix` on `n_a`; P and Q are eigenstates, no dense `H_Q`) and `A` the dressed dipole–dipole angular part, curve `μ⁴/r⁶`; zero if `Q` empty;
  panics on P–Q degeneracy (e.g. zero field with `ñ_max_p ≥ 2`).
- Tests: layout and channel count, thresholds = sums of dressed monomer energies (diagonalised
  independently per `m_n`, 1e-12·B), dipole–dipole masking symmetric and parity-conserving,
  `long_range` term, modifiers `electric_field` (thresholds again), `n_tilde_max_q`, `l`, `n_tilde_max_p`; Van Vleck: `ñ ≤ 1` + `Q` up to `ñ ≤ 4` vs `ñ ≤ 4` lowest adiabats (error order 6 → 8.8 in `r`, 2e-3× at 400 bohr), empty `Q`;
  channel count with all dressed states.

### `src/problems/single_chan.rs` — `"single channel"` (graph, RM-1 6e)
- `SingleChanBasis { l }`, `SingleChanParams { mass, pec, pec_scaling }` — `Parameters`,
  same JSON as before.
- `build` — one channel `|l⟩` (one-factor space), reduced mass `mass`, radial term `pec`
  (masking `[[1]]`, `pec.scaled_interactions(pec_scaling)`).
- Calculations from `cc_calculations::calculations::single_channel`: `pec scan` (`distance`),
  `scattering scan`, `bound states scan` (grid: basis + params + calc mods; search: params +
  `energy`). Private `basis_mods` (`l`), `params_mods` (`mass`, `pec_scaling` as
  `PecScalingChange` via `update_input`).
- Test: system layout, `l` and `pec_scaling` modifiers. CLI outputs bit-identical to `21883f0`.

## Conventions and invariants

- Calculation and modifier names are the user-facing strings in input JSON; `schema()`
  advertises them.
- All problems are graph `Problem`s: they build once; changes go through inputs.
