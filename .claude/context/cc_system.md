<!-- synced: ee97779 -->
# cc_system

Turns a basis plus operator/potential *specifications* into a parametrised coupled-channel
system. `System` holds a type-erased parameter registry, builds the asymptotic Hamiltonian as
`AngularBlocks` (one block per orbital `l`) and the radial coupling as masked potentials, and
rebuilds only the affected parts when parameters change. Entry points: `HamiltonianSpec`,
`System::new`, `System::modify_params`, `#[derive(Parameters)]`.

**Depends on (internal):** `coupled_chan` (`AngularBlocks`, `Masked`, `DynInteraction`,
`Matrix`), `hilbert_space[faer]` (bases, `Operator`), `spin_algebra` (`Angular`,
`get_spin_basis`), `cc_derive` (re-exported `Parameters` derive), `cc_qol_utils` (`HashVec`,
`Composite`, `CloneAny`) · **Used by:** `atomic_systems` (operator/potential specs),
`cc_calculations` (calculations on `System`), `cc_problems`.

External: `anyhow`, `serde`, `schemars`, `smallvec` (re-exported for `param_ids!`).

## Files

### `src/lib.rs`
- Type aliases: `Operator = hilbert_space::operator::Operator<Matrix>`,
  `CouplingPotential = Masked<DynInteraction>`, `Coupling = Composite<CouplingPotential>`.
- `System` (struct) — registry (private), `OrbitalBasisElements` (private), `pub`
  `operator_specs`/`potential_specs` (`HashVec<Box<str>, Dyn…Spec>`), `pub operators`
  (`HashVec<_, (coupling factor, AngularBlocks)>`) and `pub potentials`
  (`HashVec<_, CouplingPotential>`).
  - `new(spec, registry)` — evaluates every operator spec per `l` block and every potential spec
    as masking over the full basis plus radial curve.
  - `modify_params(modifications)` — applies a `ParamModifications`, then rebuilds operators
    whose `build_params` changed (matrix) or `coupling_params` changed (factor), and potentials
    whose `build_params` changed (masking) or `curve_params` changed (curve).
  - `angular_blocks()` — `Σ factor · blocks` (factor-0 terms skipped after the first); zero
    blocks if there are no operators.
  - `coupling()` — `Composite` of potentials whose masking is not identically zero (empty
    `Composite` if none).
  - `param_registry()`, `basis()`.

### `src/parameters.rs`
- `Parameters` (trait) — `type Ids`, `PARAM_COUNT`, `ids()` (= `ids_at(0)`), hidden
  `ids_at(offset)`, `registry(&self)`; implemented by `#[derive(Parameters)]` (see
  `cc_derive.md`).
- `ParameterRegistry` (struct) — `Vec<Box<dyn CloneAny>>` indexed by id: `push`, `extend`,
  `modify(id, value) -> bool` (replaces only if different), `get`/`get_mut` (panic on downcast
  failure).
- `TypedParamId<T>` — typed index (`Copy`, `Eq`); `vanish()` → untyped `ParamId`.
- `ParamId(usize)`, `ParamIds` (`SmallVec<[ParamId; 4]>`, derefs to a slice).
- `param_ids![…]` (macro, exported) — builds `ParamIds`.

### `src/hamiltonian_spec.rs`
- `HamiltonianSpec { basis, operators, potentials }` — named specs (`HashMap<Box<str>, …>`);
  `new(basis)`, `add_operators`, `add_potentials`.
- `OperatorSpec` (trait, `Send + Sync`) — `build_params`, `matrix(elements, registry)` (one `l`
  block), `coupling_params`, `coupling(registry)` (scalar factor).
- `PotentialSpec` (trait, `Send + Sync`) — `build_params`, `coupling_masking(elements,
  registry)` (full basis), `curve_params`, `curve(registry) -> DynInteraction`.
- `DynOperatorSpec`, `DynPotentialSpec` — `Arc` wrappers with `Deref` to the trait object.

### `src/orbital_basis.rs`
- `OrbitalBasisElements` — full basis reordered by `l` (stable sort) plus per-`l` index groups.
  `from_orbital(full_basis, &OrbitalBasis)`, `new(full_basis, l_id, element_to_l)`,
  `new_implicit(full_basis, l)` (one block, `l` not in the basis), `angular_iter()`,
  `get_angular_blocks(f)`, `zero_angular_block()`.
- `OrbitalBasis { l: BasisId<Angular> }` — orbital subspace; `new(recipe, &mut SpaceBasis)`.
- `OrbitalRecipe` (serde/schema enum) — `Single(l)` (`|l 0>`), `LMax(l_max)` (`|l 0>`,
  `l ≤ l_max`), `LMaxProjections(l_max)` (`|l m>`); `basis()`, `magnitudes()`.
- `OrbitalParity` (serde/schema enum) — `All`/`Even`/`Odd`; used by problem inputs.

### `src/param_modifications.rs`
- `ParamModifications<F>` — wraps `FnOnce(&mut ParameterRegistry) -> ParamIds` returning the
  ids that actually changed. `new`, chained `modify(id, value)` (applies the new value, then the
  earlier modifications), `into_dyn`.
- `DynParamModifications` — boxed version.
- `new_param_modifications(id, value)` (fn) — single-value modification.

## Conventions and invariants

- Basis order: `full_basis` is sorted by `l`, and the `AngularBlocks` and potential maskings use
  that order, so `asymptote_channels` and couplings agree channel by channel.
- Operators are block-diagonal in `l` (asymptotic Hamiltonian); potentials act on the full
  basis and may couple different `l`.
- Parameter ids are positions in the registry; a `TypedParamId` from one `Parameters` struct is
  valid only for the registry built from that struct.
- Order of `operators`/`potentials` comes from `HashVec::from_hashmap` (HashMap iteration; see
  todo list).
