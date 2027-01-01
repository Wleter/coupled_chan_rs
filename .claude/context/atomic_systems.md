<!-- synced: 1123b72 -->
# atomic_systems

Physics building blocks for concrete systems: serde/schema *recipes* that push atom, diatom and
rotor+atom structures into a `hilbert_space::FactorSpace`, coefficient-free `FactorOperator`s for
their Hamiltonian terms (hyperfine, Zeeman, rotation, spin-rotation, anisotropic hyperfine,
spin-spin, PES projectors), and serde-configurable interaction curves (`Interactions`) with
spin-resolved PEC/PES and scalings. Inputs are in physical units (`unit_systems::Scalar`) and
converted to atomic units.

**Depends on (internal):** `cc_system` (`Parameters` derive on `AtomParams`, channel names, graph and `HamiltonianBuilder` helpers), `coupled_chan` (interactions, `DynInteraction`),
`hilbert_space` (`FactorSpace`, `factor_mel!`, `Braket`), `spin_algebra` (spins, Wigner
symbols, reduced matrix elements), `unit_systems` (`Scalar`, converter, `CODATA_2022`);
dev: `cc_math_utils` · **Used by:** `problems/*` (problem
definitions), `cc_calculations` (`potential_scalings.rs` uses the PEC/PES scaling types,
`modifier.rs` `OrbitalRecipe`).

## Files

### `src/lib.rs`
- `Parity` (serde enum, default `Even`, `PartialEq`) — `All`/`Even`/`Odd` of `n + l`, used by
  `TRAMRecipe`.
- `ExchangeSymmetry { Distinguishable, Bosons, Fermions }` — exchange symmetry of a pair of
  identical/different subsystems, `sign() -> Option<i32>` (eigenvalue of the exchange); used by
  `rotor_rotor`.
- `HalfU32Scheme`, `HalfI32Scheme` — schema-only stand-ins for `HalfU32`/`HalfI32` fields.

### `src/orbital.rs` (no `cc_system` use)
- `OrbitalRecipe` (serde enum, `Copy`, `PartialEq`, default `Single(0)`) — `Single(l)`,
  `LMax(l_max)`, `LMaxProjections(l_max)`; `basis()` (`Angular` states, `m = 0` except
  `LMaxProjections`), `magnitudes()`.
- `OrbitalParity` (serde enum, `PartialEq`) — `All`/`Even`/`Odd`, `allows(l)`; used by
  `StateSelection`.

### `src/selection.rs`
- `StateSelection { projection: Option<HalfI32>, l_parity: OrbitalParity }` (serde, `Parameters`; flattened into the basis recipes of problems), `allows(projection, l)`.

### `src/particle.rs` — names of single-particle states
- `ParticleEigenstate { energy, projection, labels }`; `numbered_states(all eigenstates) -> Vec<cc_system::ParticleState>` —
  levels from 0 by energy (`coupled_chan::asymptotic::level_numbers`), ties by projection, then labels.

### `src/atom.rs` — atoms on `FactorSpace`, their eigenstates
- `AtomRecipe { name, s, i }` — equal recipes mean identical atoms
  (`DiatomRecipe::is_homonuclear`); `TwiceSpin` = `SpinPair<HalfU32, HalfU32>`.
- `AtomStructure` (trait) — `push(space, recipe)`, `projection(ProductState)`, coefficient-free
  `FactorOperator`s `hifi` (`s·i`), `zeeman_e` (`−s_z`), `zeeman_n` (`−i_z`).
- `UncoupledAtom { s, i }`, `CoupledAtom { f }` implement it.
- `atom_eigenstates(recipe, AtomFactors { hifi, zeeman_e, zeeman_n }) -> AtomEigenstates { names, energies, vectors }`: columns
  of `vectors` in level order, rows `atom_products(recipe)` = `(|s m_s⟩, |i m_i⟩)` by `m_f`, then `m_s` fastest; `names` = `ParticleState` with labels
  `[f, m_f]`, `f` by rank within `m_f` (reversed for `a_hifi < 0`); sign: largest coefficient in `|(s i) f m_f⟩` positive.
- `atom_eigenstates_node(graph, recipe, AtomParamsInputs, b_field) -> Node<AtomEigenstates>`.

### `src/diatom.rs` — diatoms on `FactorSpace`
- `DiatomRecipe { atom_a, atom_b, l: OrbitalRecipe }`, `is_homonuclear`; aliases `SpinSTot`, `SpinITot`, `SpinFTot`; `homo_nuclear_symmetry(S, I, l)`.
- `Atom { A, B }` with private reduced elements of one atom's spin in a coupled pair / in `F`
  (`red_spin_in_pair`, `red_s_in_f`, `red_i_in_f`), shared by all coupled representations.
- `DiatomStructure` (trait) — `push`, `projection`, `l` (block key), `hifi(Atom)`,
  `zeeman_e(Atom)`, `zeeman_n(Atom)`.
- `AtomPair<A: AtomStructure> { atom_a, atom_b, l }` (delegates; `atom(Atom)`), aliases
  `UncoupledDiatom`, `CoupledFDiatom`; `CoupledSIDiatom { s_tot, i_tot, l }` (+
  `spin_projector(S)`, `second_order_so()`, `transformation(basis, [&products_a, &products_b])` = `⟨S M_S, I M_I|m_sa m_ia m_sb m_ib⟩` for `cc_system::named_channels`), `CoupledFTotDiatom { f_tot, l }`, `CoupledDiatom
  { fl_tot }` (all `m_l` always); the last three have `allowed_for_identical_atoms(labels)`.
- `spin_spin_curve(dipole: bool, second_order_so: Option<&Interactions>) -> Option<_>` — `−α²/r³` if `dipole`, plus the optional curve
  (radial part of `second_order_so`).
- `spin_spin_term(&mut HamiltonianBuilder, (spin_spin, spin_orbit), |s| op) -> Node<bool>` — optional radial term `spin_rot_coupling`
  with this curve, for any structure (rotor + atom too); returns the node of whether it is included.

### `src/tram.rs` — TRAM states (no `cc_system` use)
- `AngularCoupled` = `SpinPair<u32, u32>` (`|(n l) N M_N⟩`).
- `TRAMRecipe { n_max, l_max, n_tot, parity }` (`PartialEq`), `basis()` — states ordered by `l`,
  `n`, then `N`, `M_N`; `TotalRotationRecipe` (`Single`, `SingleWithProjection`,
  `SingleWithProjections` (one `N`, all `M_N`), `UpTo`,
  `UpToAllProjections`), `max_value()`.

### `src/rotor.rs` — rotor with spins and its field dressing
- `RotorRecipe { name, s, i_a, i_b }` (`PartialEq`), `is_fermion` (half-integer total spin).
- `RotorSpins { s, i_a, i_b }` — `push` (order `s_r, i_ra, i_rb`), nuclei selected by
  `diatom::Atom`; `i(atom)`, `projection`, `hifi(atom)`, `zeeman_e`, `zeeman_n(atom)` (via an
  `UncoupledAtom` view of `s` and `i`).
- `RotorRotation { n: FactorId<Angular> }` — `push(space, n_max)` (`|n m_n⟩` ordered by `n`);
  `rot_energy` (`n²`), `rot_energy_distortion` (`−n⁴`), `stark_effect` (`−cos θ`, field along
  `z`), `axis(q)` (`C^(1)_q(r̂)`); `dressing(space, hamiltonian, n_tilde_max) -> Eigenstates<HalfI32>` —
  a basis of the rotation factor in blocks of `m_n`, label `ñ = |m_n| + rank`, keeps `ñ ≤ n_tilde_max`, order
  `m_n` then `ñ`; the caller passes the coefficient-full rotor Hamiltonian; `dressed_energies(space, hamiltonian)` —
  all states `ñ ≤ n_max` with energies; crate-private `dressed_alike(space, other, states)` — the states of
  another rotation with the same coefficients.
- `DressedRotation { n_tilde, m }` — dressed label; not an angular momentum; `labels(&basis)` of the states of `dressing`.
- `Rotor { spins, rot }` — `push(space, recipe, n_max)`, `projection`, `spin_e_rot`,
  `spin_n_rot(atom)`, `aniso_hifi(atom)` (uncoupled `n`).

### `src/rotor_rotor.rs` — two rotors + `|l m_l⟩`, undressed and dressed
- `RotorRotorRecipe { rotor_a, rotor_b, n_max, l: OrbitalRecipe }` (serde), `is_identical`,
  `exchange_symmetry` (identical → bosons/fermions by `RotorRecipe::is_fermion`, i.e. half-integer
  `s + i_a + i_b`; else distinguishable).
- `RotorRotor { rotor_a, rotor_b: Rotor, l, exchange }` — `push` (order rotor `a`, rotor `b`, `l`),
  `projection`, `l`; `dipole_dipole` (`−√6 [C¹(r̂_a) ⊗ C¹(r̂_b)]² · C²(R̂)`, as 9 terms of
  single-factor parts so each part is expressed in the dressed states of its own factor); `dressed(space,
  hamiltonian_a, hamiltonian_b: Option, n_tilde_max) -> DressedRotorRotor` — identical rotors take
  `None` and rotor `b` gets the coefficients of rotor `a`'s states (`dressed_alike`) (panics on a mismatch either way).
- `DressedRotorRotor` (pub `spins_a, n_a, spins_b, n_b, l, exchange`; private
  dressed space, `energies_a`) — `space`, `projection`, `l`,
  `symmetrised(&basis) -> Basis<K>` (only the allowed sign, same block keys; swap `a`/`b` factor indices, phase
  `(−1)^l`; panics for distinguishable rotors or a basis of another space); private
  `exchange_partner`.
- `DressedRotorRotor::channel_states(&symmetrised basis) -> cc_system::ChannelStates` — names `[l, m_l, n_a, m_a, …, n_b, m_b, …]`
  (`n` = `ñ`; then `m_s`, `m_i_a`, `m_i_b` of nonzero spins, suffix `_a`/`_b`), levels over all `ñ ≤ n_max` and spin
  projections; `U` is diagonal `±1`: positive coefficient of the product with the labels in the order of the name.
  `DressedRotorRotor::all_name_fields()` — the fields with all spins nonzero, for the input schema.
- Operators of `RotorRotor` are assembled in bases of the dressed `space()` as they are (undressed rotation factors have
  `(n_max + 1)²` states).

### `src/microwave.rs` — microwave fields dressing rotors (RM-18)
- `MicrowaveField { photon_number: FactorId<i32> }` — `push(space, range)`, one factor for each field, shared by the molecules; `photons()` (`N`),
  `coupling(&RotorRotation, Polarization)` of one molecule in units of `Ω = μF/√3` (`−(√3/2)(d a + h.c.)`, so `n = 0 → 1` has `Ω/2`).
- `Polarization` — real normalised `[c_−1, c_0, c_1]`: `SIGMA_PLUS`, `SIGMA_MINUS`, `PI`, `new` (panics if not normalised), `elliptical(ξ)`, `components()`.

### `src/rotor_atom.rs` — rotor + atom on `FactorSpace`
- `RotorAtomRecipe { rotor: RotorRecipe, atom, tram }` (`PartialEq`).
- `RotorAtom { rotor: RotorSpins, atom: UncoupledAtom, tram }` — `push` (factor order `s, i, s_r,
  i_ra, i_rb, tram`), `projection`, `l` (block key); operators `rot_energy` (`n²`),
  `rot_energy_distortion` (`−n⁴`), `spin_e_rot`, `spin_n_rot(atom)`, `aniso_hifi(atom)`,
  `pes_legendre_component(λ, S)` (spin projector × `P_λ`), `second_order_so`.

### `src/atom_operators.rs`
- `ELECTRON_G_FACTOR`, `electron_g_e()`.
- `AtomParams { a_hifi, g_e, g_n }` (`Parameters` → `AtomParamsInputs`, `PartialEq`,
  serde; `g_e` defaults to the free-electron value).

### `src/operator_mel.rs`
- Matrix-element helpers: `dot_coupled` (`s₁·s₂` in a coupled pair, used by `atom`),
  `spin_sum_projection_uncoupled` (projector on a total spin of two uncoupled spins, used by
  `rotor_atom`), `combined_projection` and `rank_two_spin_product` (`[s₁ ⊗ s₂]^(2)` of uncoupled
  spins with `dot_product_separation`; used by `rotor`, `rotor_atom`), `harmonic_component(l, k, q)`
  (`⟨l' m'|C^(k)_q|l m⟩`; used by `rotor`, `rotor_rotor`).

### `src/interactions.rs`
- Serde curve components → `coupled_chan` interactions: `C_N`, `Exp`, `Analytic`,
  `LennardJones`, `MorseLongRange`, `Spline` (reads a JSON file).
- `Interactions` (enum) — `Null`, the above, `Transition`, `Composite(Vec)`; `interactions()`
  builds a `DynInteraction`, `scaled_interactions(PecScaling)` applies the scaling.
- `SwitchingRegion` (`SinTransition`), `null_interactions()`.
- `SpinConfiguration` — named multiplicities or `Spin(S)`; equality via `as_spin()`;
  `get_configurations(max)`.

### `src/interactions/pec.rs`
- `PecPolarizations` (`S → Interactions`; `scaled_curve(S, scalings) -> Option`),
  `PecPolarizationScalings` (`S → PecScaling`; `apply(scaling, curves)` — one or all
  configurations of `curves`); both `PartialEq`, like all `Interactions` types (graph inputs).
- `PecScaling { short_range, long_range, full }` (`new`, `modify(value, type)`),
  `PecScalingType`; modifier values `PecScalingChange { scaling, scaling_type }` (one curve) and
  `PecPolarizationScaling` (plus optional `configuration`).

### `src/interactions/pes.rs`
- `PesInteractions` — `LegendreComponents(λ → Interactions)` or `Transition` of two PES;
  `components()` (ascending), `legendre_component(λ)` (missing λ → `Null`).
- `PesPolarizations` (`components(S) -> Option`, `scaled_component(S, λ, scalings) -> Option`),
  `PesPolarizationScalings` (`S → PesScalings`; `apply(scaling, pes)` — one or all
  configurations; replaces a scaling of the same components or adds it); all `PartialEq`.
- `PesScalings(Vec<PesScaling>)` — `legendre_component(λ)` multiplies all matching scalings.
- `PesPolarizationScaling` (input record) → `into_pes_scaling`.

## Conventions and invariants

- Operators are coefficient-free `FactorOperator`s over factor ids; the numeric prefactors are
  graph nodes of the problem (`problems/*`).
- New operators are composed from `spin_algebra::ops` theorem factors.
- Zeeman matrices are `−m`-type (`H_Z = −g μ B m`, `g` carrying its sign).
- Scalars are converted with `atomic_units::units_converter()` at build time; curves are in
  hartree and bohr.
- Equivalence of representations is tested by comparing spectra, not matrices.
