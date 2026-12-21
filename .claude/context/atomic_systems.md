<!-- synced: ce775c9 -->
# atomic_systems

Physics building blocks for concrete systems: serde/schema *recipes* that push atom, diatom and
rotor+atom structures into a `hilbert_space::FactorSpace`, coefficient-free `FactorOperator`s for
their Hamiltonian terms (hyperfine, Zeeman, rotation, spin-rotation, anisotropic hyperfine,
spin-spin, PES projectors), and serde-configurable interaction curves (`Interactions`) with
spin-resolved PEC/PES and scalings. Inputs are in physical units (`unit_systems::Scalar`) and
converted to atomic units.

**Depends on (internal):** `cc_system` (`Parameters` derive on `AtomParams`), `coupled_chan` (interactions, `DynInteraction`),
`hilbert_space[faer]` (`FactorSpace`, `factor_mel!`, `Braket`), `spin_algebra` (spins, Wigner
symbols, reduced matrix elements), `unit_systems` (`Scalar`, converter, `CODATA_2022`),
`cc_qol_utils` (`Composite`, `Pair`); dev: `cc_math_utils` · **Used by:** `cc_problems` (problem
definitions), `cc_calculations` (`graph/potential_scalings.rs` uses the PEC/PES scaling types,
`graph/modifier.rs` `OrbitalRecipe`).

## Files

### `src/lib.rs`
- `Parity` (serde enum, default `Even`, `PartialEq`) — `All`/`Even`/`Odd` of `n + l`, used by
  `TRAMRecipe`.
- `HalfU32Scheme`, `HalfI32Scheme` — schema-only stand-ins for `HalfU32`/`HalfI32` fields
  (ATOM-1).

### `src/orbital.rs` (no `cc_system` use)
- `OrbitalRecipe` (serde enum, `Copy`, `PartialEq`, default `Single(0)`) — `Single(l)`,
  `LMax(l_max)`, `LMaxProjections(l_max)`; `basis()` (`Angular` states, `m = 0` except
  `LMaxProjections`), `magnitudes()`.
- `OrbitalParity` (serde enum, `PartialEq`) — `All`/`Even`/`Odd`, `allows(l)`; used by problem
  inputs.

### `src/atom.rs` — RM-1 atoms on `FactorSpace` (no `cc_system` use)
- `AtomRecipe { name, s, i }` — equal recipes mean identical atoms
  (`DiatomRecipe::is_homonuclear`); `TwiceSpin` = `SpinPair<HalfU32, HalfU32>`.
- `AtomStructure` (trait) — `push(space, recipe)`, `projection(ProductLabels)`, coefficient-free
  `FactorOperator`s `hifi` (`s·i`), `zeeman_e` (`−s_z`), `zeeman_n` (`−i_z`).
- `UncoupledAtom { s, i }`, `CoupledAtom { f }` implement it. Tests: states, equal spectra.

### `src/diatom.rs` — RM-1 diatoms on `FactorSpace`
- `DiatomRecipe { atom_a, atom_b, l: OrbitalRecipe }`, `is_homonuclear`; aliases `SpinSTot`, `SpinITot`, `SpinFTot`; `homo_nuclear_symmetry(S, I, l)`.
- `Atom { A, B }` with private reduced elements of one atom's spin in a coupled pair / in `F`
  (`red_spin_in_pair`, `red_s_in_f`, `red_i_in_f`), shared by all coupled representations.
- `DiatomStructure` (trait) — `push`, `projection`, `l` (block key), `hifi(Atom)`,
  `zeeman_e(Atom)`, `zeeman_n(Atom)`.
- `AtomPair<A: AtomStructure> { atom_a, atom_b, l }` (delegates; `atom(Atom)`), aliases
  `UncoupledDiatom`, `CoupledFDiatom`; `CoupledSIDiatom { s_tot, i_tot, l }` (+
  `spin_projector(S)`, `second_order_so()`), `CoupledFTotDiatom { f_tot, l }`, `CoupledDiatom
  { fl_tot }` (all `m_l` always); the last three have `allowed_for_identical_atoms(labels)`.
- Tests: states, identical-atom counts, equal spectra of all five (8.7e-15 relative).
- `spin_spin_curve(second_order_so: Option<&Interactions>)` — `−α²/r³` plus the optional curve
  (radial part of `second_order_so`).

### `src/tram.rs` — TRAM states (no `cc_system` use)
- `AngularCoupled` = `SpinPair<u32, u32>` (`|(n l) N M_N⟩`).
- `TRAMRecipe { n_max, l_max, n_tot, parity }` (`PartialEq`), `basis()` — states ordered by `l`,
  `n`, then `N`, `M_N`; `TotalRotationRecipe` (`Single`, `SingleWithProjection`,
  `SingleWithProjections` (one `N`, all `M_N`), `UpTo`,
  `UpToAllProjections`), `max_value()`. Tests: each variant.

### `src/rotor_atom.rs` — RM-1 rotor + atom on `FactorSpace`
- `RotorRecipe { name, s, i_a, i_b }`, `RotorAtomRecipe { rotor, atom, tram }` (`PartialEq`).
- `Rotor { s, i_a, i_b }` — nuclei selected by `diatom::Atom`; `i(atom)`, `projection`,
  `hifi(atom)`, `zeeman_e`, `zeeman_n(atom)` (via an `UncoupledAtom` view of `s` and `i`).
- `RotorAtom { rotor, atom: UncoupledAtom, tram }` — `push` (factor order `s_r, s, i, i_ra,
  i_rb, tram`), `projection`, `l` (block key); operators `rot_energy` (`n²`),
  `rot_energy_distortion` (`−n⁴`), `spin_e_rot`, `spin_n_rot(atom)`, `aniso_hifi(atom)`,
  `pes_legendre_component(λ, S)` (spin projector × `P_λ`), `second_order_so`.
- Tests: states, rotation and spin–rotation spectra, `λ = 0` projectors sum to 1.

### `src/atom_operators.rs`
- `ELECTRON_G_FACTOR`, `electron_g_e()`.
- `AtomParams { a_hifi, g_e, g_n }` (`Parameters` → `AtomParamsInputs`, `PartialEq`,
  serde; `g_e` defaults to the free-electron value).

### `src/operator_mel.rs`
- Matrix-element helpers: `dot_coupled` (`s₁·s₂` in a coupled pair, used by `atom`),
  `spin_sum_projection_uncoupled` (projector on a total spin of two uncoupled spins, used by
  `rotor_atom`).

### `src/interactions.rs`
- Serde curve components → `coupled_chan` interactions: `C_N`, `Exp`, `Analytic`,
  `LenardJones`, `MorseLongRange`, `Spline` (reads a JSON file).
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
  graph nodes of the problem (`cc_problems`).
- New operators are composed from `spin_algebra::ops` theorem factors.
- Zeeman matrices are `−m`-type (`H_Z = −g μ B m`, `g` carrying its sign).
- Scalars are converted with `atomic_units::units_converter()` at build time; curves are in
  hartree and bohr.
- Equivalence of representations is tested by comparing spectra, not matrices.
