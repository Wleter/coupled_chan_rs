<!-- synced: 7cd7507 -->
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
- Re-exports `Graph`, `GraphBuilder`, `Input`, `Node`, `derived!` from `incremental_graph`, `GraphParameters` (trait + derive), and the `system` items below.
- `graph/parameters.rs`: `GraphParameters` (trait) — `Inputs: Copy + Send + Sync + 'static`, `add_inputs(self, &mut GraphBuilder)` moves values into graph inputs; implemented by the derive (`NameInputs` handle struct, nested via `#[parameter(nested)]`).
- `graph/system.rs`:
  - `Channels` (`PartialEq`) — channel layout: `l` and size per block; `of_basis(basis, l_of_key)`, `l()`, `sizes()`, `size()`, `angular_blocks(Vec<Matrix>)` (attaches `l`, checks shapes), `zero_blocks()`.
  - `AsymptoticTerm { name, factor, blocks: Arc<AngularBlocks> }`, `RadialTerm { name, masking: Arc<Matrix>, curve: DynInteraction }`.
  - `SystemBuilder<I>` — `new(GraphBuilder, inputs, channels node, red_mass node)`, `graph()`, `inputs()`, `channels()`, `asymptotic_term(name, factor node, blocks node)`, `asymptotic_terms(Node<Vec<_>>)`, `radial_term(name, masking node, curve node)`, `radial_terms(Node<Vec<_>>)`, `build()`.
  - `SystemInputs<'a, I>` — input-only view (`handles()`, `get(Input)`, `set`, `update`); cannot request derived nodes, so changes through it never trigger recomputation in between.
  - `System<I>` (`Clone`) — `inputs()`, `inputs_mut() -> SystemInputs`, `compute_outputs()` (so clones share them), `get`/`set`/`update` (forward to `Graph`), `channels()`, `red_mass()`, `asymptotic_terms()`, `asymptotic()` (zero blocks + Σ nonzero-factor terms), `radial_terms()`, `coupling()` (`Composite` of nonzero maskings, cloned into `Masked`).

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
- `OrbitalParity` (serde enum, `PartialEq`) — `All`/`Even`/`Odd`, `allows(l)`; used by problem
  inputs. `OrbitalRecipe` is `PartialEq` too (graph inputs).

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
- `graph::System`: terms keep registration order (lists flattened in place); names unique per
  kind (asymptotic / radial) and every term checked against `Channels` when the term lists are
  computed (panics). Maskings use the full-basis order of `FactorOperator::assemble`, which is
  the block order of `AngularBlocks::as_matrix`. Single-term registration keeps factor and
  matrix in separate nodes, so a factor change only recomputes the lists and the sum.
