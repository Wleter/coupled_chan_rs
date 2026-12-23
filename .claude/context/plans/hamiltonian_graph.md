# RM-1: Hamiltonian as an incremental graph

Branch `hamiltonian_refactor` (code and context). Prototype: commit after each reviewed subtask;
history may be rewritten before merging.

## Goal

Replace the fixed pipeline "filtered product basis → operators from matrix elements → per-`l`
blocks + masked potentials" (`cc_system::HamiltonianSpec`, `System`, `ParameterRegistry`) by a
graph in which every piece of the construction (parameters, bases, transforms, operators,
outputs) is a node. A change recomputes only the nodes that depend on it. Bases and operators
are general enough for e.g. field-dressed monomer states truncated below the dressing basis,
second-order (Van Vleck) corrections from excluded states, and exchange-symmetrised bases.

## Mathematical model

### Bases

A *basis* `B` is a finite label set `L(B)` with an isometric embedding
`E_B : ℂ^{L(B)} → H(B)` (`E_Bᵀ E_B = I`, real in practice) into an ambient space `H(B)`; its
vectors are the columns of `E_B`.

- **Factor.** `F` with an orthonormal labelled basis, `E = I`. A factor may itself be a direct
  sum of irreducible pieces with tagged labels, e.g. `⊕_{l ≤ l_max} V_l` with labels `|l m⟩`,
  or `|(n l) N M⟩` for TRAM (this is today's `SubspaceBasisOf`).
- **Product.** `B₁ ⊗ … ⊗ B_k`, `L = L₁ × … × L_k`, `E = E₁ ⊗ … ⊗ E_k`.
- **Selection.** `B|_S`, `S ⊆ L(B)`, `E' = E J_S` with `J_S` the inclusion of the selected
  coordinate vectors (filters: total projection, parity, `ñ ≤ ñ_max`, P and Q partitions).
- **Transform.** `B·U` with `U : ℂ^{L'} → ℂ^{L(B)}` an isometry and new labels `L'`
  (`E' = E U`). Orthogonal if `|L'| = |L(B)|`, truncating otherwise. Covers eigenvector
  transforms (dressing), sparse fixed transforms (exchange symmetrisation, recoupling such as
  today's `operator_transform_mel!`).
- **Blocking.** A key `κ : L(B) → K` partitions the labels, `B = ⊕_κ B_κ`. Transforms must be
  block-diagonal (`U` maps within blocks), so keys propagate; an operator declared block-diagonal
  must not couple blocks.

The constructors compose recursively: a basis can be a factor of a larger product (e.g. a
dressed monomer basis built from rotor ⊗ spins, then used twice in a pair basis).

Today's code builds exactly `(F₁ ⊗ … ⊗ F_k)|_S`, blocked by `l` at the end. The new model also
allows transforms before a product (cheap, structure-preserving: factor-level), transforms after
a selection (product-level, e.g. symmetrisation), and recursion. Structure is kept as long as
transforms are applied as deep as possible; after a product-level transform, operators can only
be assembled in the underlying basis and transformed.

### Operators

An operator value is a matrix between two bases with the same ambient space,
`O_{AB} = E_Aᵀ Ô E_B` (square for `A = B`, rectangular e.g. for P × Q).

1. **Symbolic leaf** on a product: `Ô = Σ_t c_t Â_t ⊗ I`, `Â_t` acting on a group `G_t` of
   factors, elements `⟨a|Â_t|a'⟩` a function of the labels (today's `operator_mel!`, one term).
2. **Linear combinations** `α O + β O'` (same pair of bases).
3. **Basis change.** For `A' = A·U`, `B' = B·V`: `O_{A'B'} = Uᵀ O_{AB} V`. If `U = U_s ⊗ I` acts
   on factor `s`, terms whose group does not contain `s` are unchanged; the others are
   transformed on their group only.
4. **Selection** `O_{A|S, B|T}`: a sub-matrix, no arithmetic.
5. **Composition through an intermediate basis** `O_{AB} O'_{BC} = E_Aᵀ Ô E_B E_Bᵀ Ô' E_C`: the
   projector onto `B` is inserted; this is where truncation enters, deliberately.
6. **Spectral decomposition** `O_{BB} = U diag(ε) Uᵀ` per block: gives the transform `B·U`
   (with a labelling rule, e.g. energy rank within a block) and the energies `ε` as a value.
7. **Element-wise (Hadamard) products** with matrices built from spectra,
   `(G ∘ O)_{ij} = g(ε_i, ε'_j) O_{ij}`.

Example (Van Vleck): with `V` the `r⁻³` coefficient of the dipole–dipole operator and `ε` the
asymptotic energies, `A = G ∘ V_{PQ}`, `G_{ik} = 1 / (ε_i − ε_k)`, the `r⁻⁶` coefficient is
`M = ½ (A V_{QP} + V_{PQ} Aᵀ)`, i.e. `M_{ij} = ½ Σ_k V_{ik} V_{kj} [1/(ε_i − ε_k) + 1/(ε_j − ε_k)]`
(constructors 1, 3, 5, 6, 7).

### Hamiltonian output

`H(r) = H_∞ + Σ_t f_t(r) M_t`: `H_∞` block-diagonal in the asymptotic key (today `l`, as
`AngularBlocks`), `M_t` operators on the final basis, `f_t` curves (`DynInteraction`). All of
them are nodes; how many radial terms there are may depend on input, so they form one value
`Vec<RadialTerm>`.

## Design

### Layer 1: `incremental_graph` (no internal deps)

- `GraphBuilder::input(init) -> Input<T>`, `derived(f) -> Node<T>` (`T: PartialEq`, early
  cutoff), `derived_no_eq(f)` (always propagates), `build() -> Graph`; a macro rule for
  creating derived nodes from a list of inputs (sugar over the `Cx` closure form, which stays
  for conditional reads).
- `Graph::get(id) -> Arc<T>`, `set(input, value)` (new revision only if the value differs),
  `update(input, f)`; `Cx::get` inside node closures records dependencies.
- Pull-based with revisions: per slot `value`, `changed_at`, `verified_at`, recorded `deps`,
  in-progress flag (cycle → panic). Recompute only if a dependency changed after `verified_at`;
  keep `changed_at` when the new value equals the old one.
- Node definitions in `Arc<[…]>`, shared; per-clone slots with `Arc` values, so `Clone` gives an
  independent copy that keeps the cache (parallel grids: one clone per thread). `&mut self`, no
  locks. Handles carry a graph id (checked in debug builds).
- Graph shape fixed at `build`; counts that depend on input live inside values.
- Not `salsa`: its clones share one cache and setting an input cancels other handles (forking
  was removed in 0.26), its queries are static functions, and it is pre-1.0 with frequent
  breaking changes.

### Layer 2: `hilbert_space`

- Factors (today's subspaces, `FactorId<T>` = today's `BasisId<T>`), `FactorSpace`, selected and
  blocked `Basis` with a general user-defined block key (trait bound, e.g.
  `Clone + Eq + Ord + Hash + Debug + Send + Sync + 'static`).
- Basis constructors as in the model, including transforms on bases (factor-level and
  product-level) and bases used as factors.
- `FactorOperator { terms }`, `Term { acting group, coef, mel: Symbolic(closure) | Dense(matrix
  on the group) }`; `operator_mel!` produces one symbolic term; `Add`, `Mul<f64>`.
- Transforms of operators (constructor 3), spectral transforms (6), Hadamard helpers (7).
- Assembly: block-diagonal, full, rectangular (bra and ket bases of the same space); pairs are
  enumerated per term by grouping elements on spectator indices (as `spectator_keys` today).

### Layer 3: `cc_system`

- `#[derive(Parameters)]` adds inputs to a `GraphBuilder` and returns typed `Input` handles;
  basis-recipe values are inputs too.
- `Problem::build` returns the builder plus output nodes (`Node<AngularBlocks>`,
  `Node<Vec<RadialTerm>>`); `System` wraps `Graph` and the outputs (`angular_blocks`,
  `coupling`, `inputs`).
- Helpers for problems: basis, operator, scaled (coupling-factor fast path), radial; transform,
  Van Vleck for the example.

### Layer 4: `cc_calculations`

- Modifications become `FnOnce(&mut Graph)` (performance to be checked); no returned id lists,
  no `ModificationAction::BasisChange` rebuild path (also removes CALC-4's comparator).

## Decisions

- Pull-based tracking with recorded reads; factorised operators from the start; basis recipe as
  graph inputs; replaces `cc_system::HamiltonianSpec`; general block keys; product-level
  transforms (symmetrisation) in the first version (needed for diatoms).

- Terms are tensor products of parts, `coef · (part_1 ⊗ part_2 ⊗ … ⊗ I)`, a part acting on a
  factor group with a symbolic or dense element; `tensor` combines operators on disjoint
  factors. Under a factor transform, single-factor parts become dense (cheap); multi-factor
  symbolic parts are densified on their group, with a configurable size limit (or none, letting
  memory run out). Reason: e.g. dipole–dipole on `[rotor A, rotor B, l]` is far too large to
  densify, but is a sum of tensor products of small factor matrices.
- Per-factor keys instead of a space id: handles and operator terms check the key of their
  factor, so after a factor transform everything not touching the replaced factor stays valid,
  and everything touching it fails loudly.

- Bases as factors (3c, first version): `push_basis` makes a factor with `InnerState` labels
  (inner labels readable through the inner handles); inner operators enter as one dense part via
  `lifted`; no inner block key on the labels (recomputed from the inner labels).

## Open questions

- 3d: block selection, first version in 3d-i: keeping one symmetry (symmetric states of
  identical bosons, even `l` for purely dipolar couplings) = passing only those states; keeping
  all = symmetry in the block key. To revisit with the user once used in a problem.
- Performance of `FnOnce(&mut Graph)` modifications in grids and searches.

## Subtasks

Status: `todo`, `in progress`, `done (<commit>)`.

1. `incremental_graph` crate with tests (recompute counts, early cutoff, conditional
   dependencies, independent clones, foreign handles) — done (46e67b0)
2. `hilbert_space`: factor spaces, blocked bases, `FactorOperator` with symbolic terms, assembly
   (square, block, rectangular), checked against current `operator_mel!` results; new types
   faer-only, `f64` elements, new module next to the old API
   - 2a. `factor_space`: `FactorSpace`, `FactorId`, `Basis<K>`, `Block` — done (54ec084)
   - 2b. `factor_operator`: `FactorOperator` with symbolic terms, `factor_mel!`/`factor_diag_mel!`,
     assembly (full, blocks, between) — done (0a7b61a)
3. `hilbert_space`: transforms (factor- and product-level), dense terms, bases as factors;
   orthogonal transform leaves eigenvalues unchanged
   - 3a. per-factor keys; factor transforms of spaces; eigen-transform helper — done
     (bbb749f)
   - 3b. parts (symbolic/dense), `tensor`, transforming operators — done (e2ce5ef)
   - 3c. bases as factors, lifting inner operators to dense parts — done (b1ee77a; first
     version, to be revised in use)
   - 3d. product-level transforms (symmetrisation), block selection
     - 3d-i. `TransformedBasis` (sparse combinations of basis states, blocked by a key of the new
       labels), `assemble_transformed(_blocks)` — done (34f7554)
     - 3d-ii. symmetrisation helper (exchange of identical factors with a phase) — done
       (4fb300d)
   - 3e. sparse `FactorTransform` matrix (`FactorTransform::sparse`, orthonormality checked), so
     hierarchical recoupling costs `O(terms)` per element instead of dense `U` — done (6ee7c55)
   - 3f. `coupling` helper (Clebsch–Gordan sparse transform of a two-factor basis factor,
     `Multiplet` trait, in `spin_algebra` behind feature `faer`; `FactorSpace::factor_labels`) —
     done (7f4da43)
4. `cc_system`: graph-based `System`, `Parameters` derive producing inputs (new code in
   `cc_system::graph`, temporary name `GraphParameters` until the old API is removed in 6)
   - 4a. `GraphParameters` trait and derive (`NameInputs` handle structs, nested) — done
     (c40286d)
   - 4b. `SystemBuilder`/`System<I>`: named asymptotic and radial terms (single nodes and
     input-dependent `Vec` nodes, registration order kept), reduced-mass output, helpers from
     `FactorOperator`/`Basis<K>` to `AngularBlocks` and full maskings; toy-problem test with
     recompute counts — done (a4c94d7; channel layout `Channels` with
     `angular_blocks(Vec<Matrix>)` instead of a separate helper, maskings are plain
     `FactorOperator::assemble`)
5. `cc_calculations`: modifications on `Graph`, `BasisChange` removed (new code in
   `cc_calculations::graph`; calc inputs stay outside the graph; each grid point copies the
   built system)
   - 5a. framework core: `Problem`, `Calc`/`DynCalc`, `GraphProblem`, `SingleCalc<I>`,
     `Modify`/`GridValue`/`ModifierRecipe`/`ModifierRegistry` (modifiers see only
     `SystemInputs`, so all are applied before recomputation), `DependenceCalc`; `GridParams`
     generic over `ModifierLookup`; shared `DynProblem` helpers — done (90706fe)
   - 5b. levels, adiabats, Hamiltonian terms (registration order), scattering on `graph`, shared
     `collision_w_matrix` — done (21883f0)
   - 5c. bound states and resonances, with the physics decoupled from `cc_calculations` into
     `single_chan`/`coupled_chan` (atomic units, no serde or modifiers) for testability and
     sharing between old and new frameworks and with the `cc_problems` single_chan problem:
     - 5c-i. `single_chan::bound` search: `Mismatch` trait, `BoundSearch` (node-count
       bracketing, Brent/bisection, node range, order), tested on a model mismatch — done
       (b45d4b3); Brent iterates are not reused as brackets: they lie inside a bracket whose
       ends already have `t` and `t + 1` nodes, so they cannot tighten other states' brackets
     - 5c-ii. single-channel matching: `BoundaryCondition` in `cc_propagator` (not bound-specific;
       `single_channel_boundary` conversion in `single_channel`), shared `BoundRegion` (radii,
       conditions at both ends) and `WaveFunction<T>`; `BoundSetup<P>` over out/in propagation
       methods, `SingleChanMismatch`, wave function; Morse and box tests — done (356da96).
       `coupled_chan` gets its own `BoundSetup` (inherent methods cannot be added to the
       single_chan types) and reuses region, wave and search.
     - 5c-iii. `coupled_chan::bound` multi-channel matching (`MultiChanMismatch` with matching
       eigenvalues, `BoundSetup`), wave function (`Option`, eigenvector by index);
       `WaveFunction<Vec<f64>>::{normalized, occupations}` in `single_chan`;
       `BoundaryCondition::multi_channel_boundary` in `cc_propagator::multi_channel`; the
       propagator-creating traits moved out of `bound` into `cc_propagator` as
       `single_channel::SingleChanLogDerivMethod` and `multi_channel::LogDerivMethod` (not
       bound-specific); dev profile at `opt-level = 3` (fixes PROP-16); rotated two-channel Morse tests — done (dffeb7e..0e75baa)
     - 5c-iv. old `cc_calculations` bound states and resonances and the `cc_problems`
       single_chan problem on the core — done (66aaecd..09f326e):
       - `cc_propagator`: a `…Method` struct implementing the trait in each propagator file;
       - a: `CoupledChanPropagator: LogDerivMethod`, serde `Boundary::condition()` (scattering,
         old and graph, uses `multi_channel_boundary`); `BoundStateCalc` on
         `coupled_chan::bound` via shared `dependant_search`, `locate_states`, `bound_region`,
         `BoundSearchSettings` (flattened, same JSON), `WaveFunctionData<T>`;
         `scalar_from_f64_inplace` keeps the unit for zero (the search now sets the range ends
         through the dependant modifier, so `[0, "Gauss"]` lost its unit);
       - b: `cc_problems` single_chan: `SingleChanPropagator: SingleChanLogDerivMethod`,
         `SingleBoundary` replaced by `scattering::Boundary`, bound states on
         `single_chan::bound` with the shared helpers;
       - c: comparison with `21883f0` (release CLI, inputs in the testing worktree `cmp/`):
         single-channel bound states (Brent with wave functions, bisection with `Set` boundary,
         node range, descending), diatom bound states over energy (occupations, wave functions)
         and over field, single-channel scattering — identical; diatom scattering (`VanishingWkb`)
         differs by ≤ 6.1e-12 relative in `s_length` and ≤ 4.3e-13 in `S`, at the noise floor of
         both versions (`Im s_length` 3.1e-13); the resonance input found no states in either.
       Fixes CALC-9 (search part), CALC-11, CALC-12, PRB-1 (bound part).
     - 5c-v. graph `BoundStatesCalc` and `ResonancesCalc` — done (faff7d9..df8c34a):
       - a: `graph::BoundStatesCalc` (reuses `BoundStateCalcInput`, `locate_states`, shared
         `StateOutputs`), registries `bound_states_mods`/`bound_states_search_mods`; tested on
         the toy in a box against analytic levels (energy 5.4e-11 relative, occupations 7e-14,
         depth search 4e-15);
       - b: `refine_resonance`/`ResonanceFit` extracted from the old `ResonancesCalc` (search
         window now `|p_err|`) and shared with `graph::ResonancesCalc`; unit-tested on a model
         scattering length (p_res 7e-15, a_bg 5.6e-5, width 6.2e-5 relative); graph
         `ResonancesCalc` untested (CALC-14).
       Old CLI after the refactor vs `21883f0`: diatom bound states over energy identical, over
       field ≈ 1e-13 (same as run-to-run spread of one binary, CALC-10).
   - later: cache the block diagonalisation of the asymptotic Hamiltonian as a system output
     (energy-independent part of `Asymptote::new_angular_blocks`)
6. Port `diatom in B field` and `rotor + atom in B field`; compare outputs with the old code in
   `coupled_chan_rs_testing`. Decisions: each ported problem replaces the old one under its
   name, checked against the `21883f0` CLI (a difference is either explained as an old bug,
   recorded and fixed, or a regression); new `atomic_systems` code in new modules next to the
   old ones, which 6f deletes; not a 1:1 port: `atomic_systems` gives bases (factor handles)
   and coefficient-free `FactorOperator`s, testable without `cc_system`, and the problem wires
   coefficients and curves into the graph; all diatom representations ported (as a
   demonstration).
   - 6a. `atomic_systems` `atom`/`diatom`: `AtomStructure`/`DiatomStructure` traits, five diatom
     representations (`AtomPair<A>` for the uncoupled and F-coupled ones), SI projector and
     second-order SO; matrices equal to the old ones (≤ 1e-15), spectra of all representations
     equal (8.7e-15 relative) — done (3f14099)
   - 6b. `diatom in B field` on the graph — done (7cd7507..5b08706): `PartialEq` on inputs,
     `GraphParameters` on `AtomParams`; `atomic_systems` `PecPolarizations::scaled_curve`,
     `PecPolarizationScalings::apply`, `spin_spin_curve` (old specs reuse them); graph
     `pec_scaling_recipe`; `Problem::validate` (missing PEC is an input error); one params
     registry also for searches (PRB-1 diatom part). CLI vs `21883f0` (`cmp/diatom_*`, new
     `diatom_l_*` with identical atoms, `l ≤ 2` even, spin–orbit curve, `l`/`pec_scaling` grid,
     levels, adiabats, terms): bound energies identical / ≤ 3e-12 rel (field search 3e-13),
     occupations ≤ 1.6e-12 abs, wave functions ≤ 1.6e-13 abs, scattering lengths ≤ 4.1e-12 rel
     (`l` grid ≤ 8e-14), levels/adiabats ≤ 4e-15, term matrices to 1 ulp; no old bug found. 6Li₂ resonances 0–1000 G
     (`example_inputs/2li6/resonances.json5`): narrow 621.0 G fitted, broad ≈ 891.3 G found but not
     fitted (CALC-15), same in `21883f0`
   - 6c. `atomic_systems` TRAM / rotor + atom on `FactorSpace`, PES maskings — done
     (4d32037): `tram` (recipes and `TRAMRecipe::basis` moved, old module re-exports),
     `rotor_atom` (`RotorRecipe` moved, `RotorAtomRecipe` without `projection`/`l_parity`, which
     go to the problem's basis input as in 6b; `Rotor`, `RotorAtom`); one representation, as in
     the old code; all matrices equal to the old ones (≤ 1e-15), spectra checked analytically
   - 6d. `rotor + atom in B field` on the graph, CLI comparison (new `cmp/rotor_*` inputs) —
     done (27d8bab..74cd1b9):
     - i: `atomic_systems` `PesPolarizations::{components, scaled_component}`,
       `PesPolarizationScalings::apply` (old spec/modifier reuse them), `PesInteractions::components`
       ascending, `PartialEq` on PES inputs; graph `pes_scaling_recipe`, tested;
     - ii: `cc_problems::common` — `FieldProblem` trait + `field_calculations` (fixes PRB-1),
       `operator_term`, `register_atom`, `au_node`, `zeeman_node`, `Structure`; diatom problem on
       them (diatom CLI outputs unchanged); public for external problem crates (home: PRB-3);
     - iii: rotor problem on the graph (`validate` fixes PRB-2), old term names and JSON.
     CLI vs `21883f0` (`cmp/rotor_*`: both rotor nuclei, anisotropic hifi, distortion,
     spin–rotation, λ = 0, 1, 2, isotropic triplet scaling, spin–orbit; ~120 channels): term
     matrices identical, levels ≤ 1.2e-13 rel, adiabats ≤ 1.1e-14, scattering `Re s_length`
     ≤ 8.2e-12 rel (Im at ~1e-13 noise), S ≤ 3.2e-14 abs; top 3 bound states: 300 G ≤ 5e-11
     energy / 2.5e-11 occupations, 0 G ≤ 8.7e-10 / 4.8e-9 — within the old binary's own
     run-to-run spread at 0 G (1.1e-9 / 1.6e-8, HashMap term order), so not a regression
   - 6e. `single channel` on the graph `Problem`:
     - i: generic one-channel calculations `cc_calculations::graph::single_channel` (W from the
       radial terms' maskings and curves, `l`, red mass; potential values, scattering, bound
       states), graph `DependantSearch` generic over the bound input; tested on the toy — done
       (b3915a8);
     - ii: the problem as a thin graph `Problem` (one channel, radial term `pec`), same JSON;
       `PecScalingChange` modifier value — done (849147a). CLI vs `21883f0` (`cmp/single_*`:
       pec scan with `l = 2` and scalings, scattering over mass and over `l` × short-range
       scaling (Johnson, Airy), bound states by Brent / bisection / over `pec_scaling` with wave
       functions): all outputs bit-identical
   - 6f. remove the old API, one commit per step (PRB-3 later, separately):
     - i: `cc_calculations` old framework (`Problem`, `Calc`/`DynCalc`/`SingleCalc`/`Modified`,
       `modifications.rs`, old calcs and registries, old `potential_scalings.rs`,
       `dependant_search`); shared parts kept in place (fixes CALC-1, CALC-4, CALC-10) — done
       (5adae63);
     - ii: `atomic_systems` old bases (`atom_basis`, `diatom_basis`, `diatom_operators`,
       `tram_basis`, `rotor_atom_basis`), `OperatorSpec`/`PotentialSpec` impls, legacy
       `operator_mel` elements, old `Parameters` derives, `previous_operators` comparison tests
       (fixes ATOM-2, ATOM-5) — done (71c0278);
     - iii: `cc_system` old `System`/`hamiltonian_spec`/registry/`param_modifications`/
       `orbital_basis`, `cc_derive` `Parameters`; move `OrbitalRecipe`/`OrbitalParity` into
       `atomic_systems` (not possible in ii: the old `OrbitalBasis` uses them, a cycle); rename
       `GraphParameters` → `Parameters`; `graph` up a level; drop the now unused `cc_system`
       deps `spin_algebra`, `serde`, `schemars`, `smallvec` — done (ce775c9);
     - iv: unused `hilbert_space` `space`/`operator` items (keep what `spin_algebra` needs):
       old `SpaceBasis`/`BasisId`/`BasisElements`, `Operator<M>`, `operator_*mel!`,
       `matrix_elements.rs`; `hilbert_space` faer-only (no features; `spin_algebra` `faer`
       feature gone, `coupling` always built); benchmark ported to `factor_mel!`; old-API
       reference tests replaced by brute-force ones (fixes HS-1, HS-2; backend-agnostic matrix
       type as RM-3) — done (96a6f05);
     - v: `cc_calculations` `graph` up a level, merged with the remaining shared modules: one
       file per calculation under `calculations/`, framework at the root (`problem`,
       `dependence`, `grid`, `modifier`), `GraphProblem` replaced by a blanket `DynProblem`
       impl — done (831afdc, 2a226f0)
7. Example problem: molecule shielding in a static electric field (CaF pair, Mukherjee, Frye,
   Hutson, PRR 2023): field-dressed rotors `|ñ m_ñ⟩` (`ñ ≤ ñ_max` from `n ≤ n_max`) with spins
   and symmetrised `|l m_l⟩`, dipole–dipole `r⁻³` and Van Vleck `r⁻⁶` terms (test of
   generality) — done (63b34d0..6caf82c), `cc_problems/src/problems/molecule_shielding.rs`:
   - 7a. `cc_problems::common` `FieldProblem` → `ScanProblem` with `bound_search_mods` (only
     parameters with monotonic phase integrals: field, full curve scaling) and `levels_mods`
     instead of `magnetic_field`; `scan_calculations`; searches also over `red_mass` — done (63b34d0)
   - 7b. `atomic_systems` molecule (rotor + spins): rotation, Stark, spin terms; dressed-rotor
     transform (eigen per `m_n`, truncated) — done (d67768c; `rotor.rs`: `Rotor`,
     `RotorSpins`, `RotorRotation::dressing` → `DressedRotation`; `RotorAtom` reuses
     `RotorSpins`); dressing on the rotation factor alone (spin-free)
   - 7c. `atomic_systems` molecule pair: two dressed molecules + `|l m_l⟩`, projection, exchange
     symmetrisation, dipole–dipole operator — done (44c2cf0; `rotor_rotor.rs`: `RotorRotor`,
     `RotorRotor::dressed` → `DressedRotorRotor` with `operator` and `symmetrised_states`;
     dipole–dipole as separable single-factor parts; `ExchangeSymmetry` in `lib.rs` from
     `RotorRecipe::is_fermion`; identical rotors share rotor `a`'s dressing transform)
   - 7d. generic Van Vleck helper — done (55b4614): `hilbert_space::perturbation::van_vleck(h_p,
     h_q, v_pq)` (matrix-level; energies = eigenvalues of `H_PP`, `H_QQ`, formula in their
     eigenbases; panics on degenerate P–Q energies) and
     `FactorOperator::assemble_transformed_between`. Decided: P and Q are symmetrised selections
     of one dressed space (dressing `ñ_max` large enough for Q), cuts chosen by the problem;
     graph wiring in 7e
   - 7e. the problem: inputs, graph, calculations, tests — done. Inputs (agreed): one
     `rotor` for both molecules (always identical), `n_max` (dressing), `n_tilde_max_p:
     Option<u32>` (absent: all dressed states, no Q)
     (`n_tilde_max_q` in ii), `l`, `projection`, `l_parity`; params `electric_field`,
     `red_mass`, `rot_const`, `dipole`, `long_range: Option<Interactions>`
     - i: problem without Van Vleck (`Channels::of_transformed`, dressed monomer asymptotic
       terms, `dipole_dipole` and `long_range` radial terms, `ScanProblem`, registered) — done
       (01937a0)
     - ii: Van Vleck `r⁻⁶` term (Q basis up to `n_tilde_max_q`, `h_p`, `h_q`, `v_pq`); test:
       small P + Van Vleck vs large P adiabats at long range — done (245f199): radial term
       `van_vleck`, masking from monomer energies and the dressed dipole–dipole angular part,
       curve `μ⁴ r⁻⁶`; `Q` with the same `l`, projection and parity as the channels; `van_vleck`
       returns zero for empty `Q`. `ñ ≤ 1` + `Q` to `ñ ≤ 4` vs `ñ ≤ 4` (n_max 6, l ≤ 2, M = 0,
       10 kV/cm): lowest adiabats off by 2.4e-8 B instead of 5.1e-5 B at 400 bohr, error order
       in `r` 8.8 instead of 6.0
     - iii: example input in the testing worktree `cmp/`, CLI sanity run (levels, adiabats) —
       done (6caf82c): the author checked levels and adiabats with the CLI; the molecule recipe
       is flattened into the basis recipe (`#[serde(flatten)]`)
   - follow-ups outside RM-1: spins in the problem (RM-4), reactive short-range boundary (RM-5),
     entrance channel by name (RM-6)
   - decided for 7e (2026-12-21): spin-free first (rotation + Stark; spins later); short-range
     absorbing boundary is supplied by the author after 7e (not part of it); P/Q by per-molecule
     `ñ` cuts (dressing `n_max`, Q up to `ñ_max_q`, P with both `ñ ≤ ñ_max_p`); internal checks
     only, the author compares CaF shielding with the paper later
