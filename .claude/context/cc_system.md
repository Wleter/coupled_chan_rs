<!-- synced: ae37cc2 -->
# cc_system

Coupled-channel problem systems on an `incremental_graph` graph: parameters become graph inputs,
the asymptotic Hamiltonian (`AngularBlocks`, one block per `l`) and the radial coupling (masked
potentials) are derived nodes, so changing an input recomputes only what depends on it. Entry
points: `#[derive(Parameters)]`, `HamiltonianBuilder`, `SystemBuilder`, `System`.

**Depends on (internal):** `coupled_chan` (`AngularBlocks`, `Masked`, `Composite`, `DynInteraction`,
`Matrix`), `hilbert_space` (`Basis`; `FactorSpace`/`FactorOperator` in tests),
`spin_algebra` (`HalfI32`),
`cc_derive` (re-exported `Parameters` derive), `incremental_graph` (re-exported `Graph`,
`GraphBuilder`, `Input`, `Node`, `derived!`), `unit_systems` (`Scalar` factors); dev: `cc_math_utils` ·
**Used by:** `atomic_systems`, `cc_calculations`, `problems/*` (through `coupled_chan_rs`).

External: none.

## Files

### `src/lib.rs`
- Re-exports `Graph`, `GraphBuilder`, `Input`, `Node`, `derived!` from `incremental_graph`, `Parameters` (trait + derive), and the `system` items below.
- Type aliases `CouplingPotential = Masked<DynInteraction>`, `Coupling = Composite<CouplingPotential>`.
- `extern crate self as cc_system` — lets `cc_derive` output use `::cc_system` inside the crate and its doctests.

### `src/parameters.rs`
- `Parameters` (trait) — `Inputs: Copy + Send + Sync + 'static`, `add_inputs(self, &mut GraphBuilder)` moves values into graph inputs, `read_inputs(inputs, &mut Graph) -> Self` returns copies of their current values; implemented by the derive (`NameInputs` handle struct, nested via `#[parameter(nested)]`; other field types `Clone`).

### `src/channel_names.rs` (RM-6)
- `QuantumNumber = HalfI32`; `ParticleState { level, labels }`, `ChannelName { relative, particles: [_; 2], degeneracy }` (`numbers(form)`), `NameForm` (`Labels`, `Levels`), `NameFields { relative, labels, levels }` (`fields(form)`, of the fields without channels).
- `ChannelNames` — `new(fields, names, identical)` (panics on duplicates, wrong lengths, or identical particles not in ascending label order), `names()`, `text(index)`, `fields(form)`, `find(form, &BTreeMap<field, QuantumNumber>) -> Result<usize, ChannelNameError>` (fields of the relative motion can be left out = any; identical particles in either order), `exchange_factor(index)` (2 for identical particles with equal labels, else 1).

### `src/channel_states.rs` (RM-6)
- `ChannelStates { blocks, names }` — named channels given by a problem: per layout block the channels as columns.
- `named_channels(&basis, relative(state) -> (numbers, degeneracy), &T, names: [_; 2], vectors: [_; 2], identical, fields) -> ChannelStates`
  — steps 2–4 of "Named channels" in `plans/problem_api.md` for any pair of particles: `V = v_a ⊗ v_b`, `U = T V` (`T`: a row per
  basis state, columns = pairs of rows of `v_a`, `v_b`, `b` fastest), identical particles, then a channel per relative motion and pair,
  without vanishing columns.
- `ChannelEnergies { energies, names }` — names by energy only (flat, block by block, any order in a block).
- `AsymptoticStates { eigenstates: Eigenstates, names: Option<ChannelNames>, signs_given, mixed: Vec<bool> }` — output of the system, ascending thresholds in each block, ties by labels. Private constructors: `unnamed(H)` (diagonalises), `named(H, channels)` (thresholds `diag(UᵀHU)`; panics unless orthonormal eigenstates within 1e-10; `states` = distinct pairs of particle labels, ordered by threshold, then labels), `named_by_energy(H, energies)` (diagonalises; panics if energies differ by > 1e-10 `max\|H\|`; `states` by threshold). `mixed`: diagonalised channel with a neighbour of equal threshold in its block.

### `src/prepared_states.rs` (RM-18)
- For problems that name only some states. `PreparedStates { relative_fields, states: Vec<PreparedState { name, relative, exchange_factor, block, vector }> }` given by a problem (`name`: any
  string, e.g. `shielded`; approximate vectors are fine) → `PreparedChannels { relative_fields, channels: Vec<PreparedChannel { name, relative, exchange_factor, index: Option, weight }> }`
  in `AsymptoticStates::prepared`, by the private `PreparedChannels::find`.
- Takes the level (equal thresholds) with the largest part of the state; rotates its eigenstates so that the prepared ones come first, with their sign, and are not `mixed`.
  `index` is `None` for a weight of at most 1/2. Panics for equal names with equal relative motion, or another layout.
- `PreparedChannels::index(name, relative fields) -> Result<usize, PreparedStateError>` (left out fields: any, first in the order of the states).
  `AsymptoticStates::exchange_factor(index) -> Option<u32>`: from the names or the prepared state.

### `src/hamiltonian.rs` (RM-14)
- `Structure<S>` = `(Arc<FactorSpace>, S)`; `structure_node(graph, recipe, push)`; `au(&Scalar)` — value in atomic units.
- `ScalarSource` (trait, `au_node(self, graph) -> Node<f64>`) — `Node<f64>`, `Input<f64>`, `Input<Scalar<Q>>` (converted), pairs (product).
- `HamiltonianBuilder<I, S>` — wraps `SystemBuilder`; `new(graph, inputs, structure, basis: Node<Basis<u32>>, red_mass)` (block key = `l`), `asymptotic_term(name, factor, |s| operator)`, `radial_term(name, curve, |s| operator)`, `radial_family(keys, |k| name, curves, |s, k| operator)` (curves in the order of keys), `graph()`, `system()` (for terms of another form, channel states), `build()`.

### `src/system.rs`
- `Channels` (`PartialEq`) — channel layout: `l` and size per block; `new(l, sizes)`, `of_basis(basis, l_of_key)`, `l()`, `sizes()`, `size()`, `angular_blocks(Vec<Matrix>)` (attaches `l`, checks shapes), `zero_blocks()`.
- `AsymptoticTerm { name, factor, blocks: Arc<AngularBlocks> }`, `RadialTerm { name, masking: Arc<Matrix>, curve: DynInteraction }`.
- `SystemBuilder<I>` — `new(GraphBuilder, inputs, channels node, red_mass node)`, `graph()`, `inputs()`, `channels()`, `asymptotic_term(name, factor node, blocks node)`, `asymptotic_terms(Node<Vec<_>>)`, `radial_term(name, masking node, curve node)`, `radial_terms(Node<Vec<_>>)`, `channel_states(Node<Option<ChannelStates>>)` or `channel_energies(Node<Option<ChannelEnergies>>)` or `prepared_states(Node<Option<PreparedStates>>)` (optional, later call wins; `None` → diagonalised, no names), `build()`.
- `SystemInputs<'a, I>` — input-only view (`handles()`, `get(Input)`, `read(P::Inputs) -> P`, `set`, `update`); cannot request derived nodes, so changes through it never trigger recomputation in between.
- `System<I>` (`Clone`) — `inputs()`, `inputs_mut() -> SystemInputs`, `compute_outputs()` (so clones share them), `get`/`set`/`update` (forward to `Graph`), `channels()`, `red_mass()`, `asymptotic_terms()`, `asymptotic()` (zero blocks + Σ nonzero-factor terms), `asymptotic_states()` (cached eigenstates and names), `radial_terms()`, `coupling()` (`Composite` of nonzero maskings, cloned into `Masked`).

## Conventions and invariants

- Terms keep registration order (lists flattened in place); names unique per kind (asymptotic /
  radial) and every term checked against `Channels` when the term lists are computed (panics).
- Maskings use the full-basis order of `FactorOperator::assemble`, which is the block order of
  `AngularBlocks::as_matrix`, so asymptote channels and couplings agree channel by channel.
- Single-term registration keeps factor and matrix in separate nodes, so a factor change only
  recomputes the lists and the sum.
