<!-- synced: c40286d -->
# cc_system

Turns a basis plus operator/potential *specifications* into a parametrised coupled-channel
system: a type-erased parameter registry, the asymptotic Hamiltonian as `AngularBlocks` (one
block per `l`) and the radial coupling as masked potentials, rebuilt selectively on parameter
changes. Entry points: `HamiltonianSpec`, `System::new`, `System::modify_params`,
`#[derive(Parameters)]`. The new graph-based API (RM-1, plan `plans/hamiltonian_graph.md`) is
being built in `graph` next to the old one; the old one goes away in subtask 6.

**Depends on (internal):** `coupled_chan` (`AngularBlocks`, `Masked`, `DynInteraction`,
`Matrix`), `hilbert_space[faer]`, `spin_algebra` (`Angular`, `get_spin_basis`), `cc_derive`
(re-exported `Parameters` and `GraphParameters` derives), `incremental_graph` (re-exported
`GraphBuilder`, `Input`, `derived!` in `graph`), `cc_qol_utils` (`HashVec`, `Composite`, `CloneAny`) ·
**Used by:** `atomic_systems`, `cc_calculations`, `cc_problems`.

External: `anyhow`, `serde`, `schemars`, `smallvec` (re-exported for `param_ids!`).

## Files

### `src/lib.rs`
- Type aliases `Operator` (faer `hilbert_space` operator), `CouplingPotential = Masked<DynInteraction>`, `Coupling = Composite<CouplingPotential>`.
- `System` (struct) — registry, `OrbitalBasisElements`, `pub` spec and built `operators`/`potentials` `HashVec`s.
- `System::new(spec, registry)` — builds every operator per `l` block and every potential masking over the full basis.
- `System::modify_params` — applies `ParamModifications`, rebuilds only parts whose `build_params`/`coupling_params`/`curve_params` changed.
- `System::angular_blocks()` — `Σ factor · blocks`; `System::coupling()` — `Composite` of potentials with nonzero masking.
- `param_registry()`, `basis()`.
- `extern crate self as cc_system` — lets `cc_derive` output use `::cc_system` inside the crate and its doctests.

### `src/graph.rs` (+ `src/graph/`)
- Re-exports `GraphBuilder`, `Input`, `derived!` from `incremental_graph`, and `GraphParameters` (trait + derive).
- `graph/parameters.rs`: `GraphParameters` (trait) — `Inputs: Copy + Send + Sync + 'static`, `add_inputs(self, &mut GraphBuilder)` moves values into graph inputs; implemented by the derive (`NameInputs` handle struct, nested via `#[parameter(nested)]`).

### `src/parameters.rs`
- `Parameters` (trait) — `Ids`, `PARAM_COUNT`, `ids()`, hidden `ids_at(offset)`, `registry()`; implemented by the derive.
- `ParameterRegistry` (struct) — `Vec<Box<dyn CloneAny>>` indexed by id; `modify` returns whether the value changed; `get` panics on downcast failure.
- `TypedParamId<T>` — typed index; `vanish()` → `ParamId`.
- `ParamId`, `ParamIds` (`SmallVec`), `param_ids!` (macro).

### `src/hamiltonian_spec.rs`
- `HamiltonianSpec { basis, operators, potentials }` — named specs; `new`, `add_operators`, `add_potentials`.
- `OperatorSpec` (trait) — `build_params`, `matrix` (one `l` block), `coupling_params`, `coupling` (scalar factor).
- `PotentialSpec` (trait) — `build_params`, `coupling_masking` (full basis), `curve_params`, `curve` → `DynInteraction`.
- `DynOperatorSpec`, `DynPotentialSpec` — `Arc` wrappers.

### `src/orbital_basis.rs`
- `OrbitalBasisElements` — full basis stably sorted by `l` plus per-`l` index groups; `from_orbital`, `new`, `new_implicit` (`l` not in basis).
- `OrbitalBasis { l: BasisId<Angular> }` — orbital subspace built from an `OrbitalRecipe`.
- `OrbitalRecipe` (serde enum) — `Single`, `LMax`, `LMaxProjections`.
- `OrbitalParity` (serde enum) — `All`/`Even`/`Odd`; used by problem inputs.

### `src/param_modifications.rs`
- `ParamModifications<F>` — closure applying changes and returning changed ids; chainable `modify`, `into_dyn`.
- `DynParamModifications` — boxed version; `new_param_modifications(id, value)` (fn).

## Conventions and invariants

- `full_basis` is sorted by `l`; `AngularBlocks` and potential maskings use that order, so
  asymptote channels and couplings agree channel by channel.
- Operators are block-diagonal in `l`; potentials act on the full basis and may couple `l`.
- Parameter ids are registry positions; a `TypedParamId` is valid only for the registry built
  from the same `Parameters` struct.
- Order of `operators`/`potentials` comes from `HashVec::from_hashmap` (QOL-2).
