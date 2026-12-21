<!-- synced: 01937a0 -->
# cc_system

Coupled-channel problem systems on an `incremental_graph` graph: parameters become graph inputs,
the asymptotic Hamiltonian (`AngularBlocks`, one block per `l`) and the radial coupling (masked
potentials) are derived nodes, so changing an input recomputes only what depends on it. Entry
points: `#[derive(Parameters)]`, `SystemBuilder`, `System`. Built in RM-1 (plan
`plans/hamiltonian_graph.md`).

**Depends on (internal):** `coupled_chan` (`AngularBlocks`, `Masked`, `DynInteraction`,
`Matrix`), `hilbert_space` (`Basis`; `FactorSpace`/`FactorOperator` in tests),
`cc_derive` (re-exported `Parameters` derive), `incremental_graph` (re-exported `Graph`,
`GraphBuilder`, `Input`, `Node`, `derived!`), `cc_qol_utils` (`Composite`) ·
**Used by:** `atomic_systems`, `cc_calculations`, `cc_problems`.

External: none.

## Files

### `src/lib.rs`
- Re-exports `Graph`, `GraphBuilder`, `Input`, `Node`, `derived!` from `incremental_graph`, `Parameters` (trait + derive), and the `system` items below.
- Type aliases `CouplingPotential = Masked<DynInteraction>`, `Coupling = Composite<CouplingPotential>`.
- `extern crate self as cc_system` — lets `cc_derive` output use `::cc_system` inside the crate and its doctests.

### `src/parameters.rs`
- `Parameters` (trait) — `Inputs: Copy + Send + Sync + 'static`, `add_inputs(self, &mut GraphBuilder)` moves values into graph inputs; implemented by the derive (`NameInputs` handle struct, nested via `#[parameter(nested)]`).

### `src/system.rs`
- `Channels` (`PartialEq`) — channel layout: `l` and size per block; `of_basis(basis, l_of_key)`, `of_transformed(transformed_basis, l_of_key)`, `l()`, `sizes()`, `size()`, `angular_blocks(Vec<Matrix>)` (attaches `l`, checks shapes), `zero_blocks()`.
- `AsymptoticTerm { name, factor, blocks: Arc<AngularBlocks> }`, `RadialTerm { name, masking: Arc<Matrix>, curve: DynInteraction }`.
- `SystemBuilder<I>` — `new(GraphBuilder, inputs, channels node, red_mass node)`, `graph()`, `inputs()`, `channels()`, `asymptotic_term(name, factor node, blocks node)`, `asymptotic_terms(Node<Vec<_>>)`, `radial_term(name, masking node, curve node)`, `radial_terms(Node<Vec<_>>)`, `build()`.
- `SystemInputs<'a, I>` — input-only view (`handles()`, `get(Input)`, `set`, `update`); cannot request derived nodes, so changes through it never trigger recomputation in between.
- `System<I>` (`Clone`) — `inputs()`, `inputs_mut() -> SystemInputs`, `compute_outputs()` (so clones share them), `get`/`set`/`update` (forward to `Graph`), `channels()`, `red_mass()`, `asymptotic_terms()`, `asymptotic()` (zero blocks + Σ nonzero-factor terms), `radial_terms()`, `coupling()` (`Composite` of nonzero maskings, cloned into `Masked`).

## Conventions and invariants

- Terms keep registration order (lists flattened in place); names unique per kind (asymptotic /
  radial) and every term checked against `Channels` when the term lists are computed (panics).
- Maskings use the full-basis order of `FactorOperator::assemble`, which is the block order of
  `AngularBlocks::as_matrix`, so asymptote channels and couplings agree channel by channel.
- Single-term registration keeps factor and matrix in separate nodes, so a factor change only
  recomputes the lists and the sum.
