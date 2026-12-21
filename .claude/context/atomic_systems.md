<!-- synced: 849147a -->
# atomic_systems

Physics building blocks for concrete systems: serde/schema *recipes* that insert atom, diatom and
rotor+atom bases into a `SpaceBasis`, `OperatorSpec`/`PotentialSpec` implementations for their
Hamiltonian terms (hyperfine, Zeeman, rotation, spin-rotation, anisotropic hyperfine, spin-spin),
and serde-configurable interaction curves (`Interactions`) with spin-resolved PEC/PES and scalings.
Inputs are in physical units (`unit_systems::Scalar`) and converted to atomic units.

**Depends on (internal):** `cc_system` (spec traits, registry, `OrbitalBasis`, `Parameters`),
`coupled_chan` (interactions, `DynInteraction`), `hilbert_space[faer]` (`operator_mel!`,
`operator_diag_mel!`, `BasisId`), `spin_algebra` (spins, Wigner symbols, reduced matrix
elements), `unit_systems` (`Scalar`, converter, `CODATA_2022`), `cc_qol_utils` (`Composite`,
`Pair`); dev: `cc_math_utils` · **Used by:** `cc_problems` (problem definitions),
`cc_calculations` (`potential_scalings.rs` uses `PecPolarizationScaling`/`PesPolarizationScaling`).

## Files

### `src/lib.rs`
- `Parity` (serde enum, default `Even`, `PartialEq`) — `All`/`Even`/`Odd` of `n + l`, used by
  `TRAMRecipe`.
- `HalfU32Scheme`, `HalfI32Scheme` — schema-only stand-ins for `HalfU32`/`HalfI32` fields
  (ATOM-1).

### `src/atom.rs` — RM-1 atoms on `FactorSpace` (no `cc_system` use)
- `AtomRecipe { name, s, i }` — equal recipes mean identical atoms
  (`DiatomRecipe::is_homonuclear`); `TwiceSpin` = `SpinPair<HalfU32, HalfU32>`.
- `AtomStructure` (trait) — `push(space, recipe)`, `projection(ProductLabels)`, coefficient-free
  `FactorOperator`s `hifi` (`s·i`), `zeeman_e` (`−s_z`), `zeeman_n` (`−i_z`).
- `UncoupledAtom { s, i }`, `CoupledAtom { f }` implement it. Tests: states, equal spectra.

### `src/diatom.rs` — RM-1 diatoms on `FactorSpace`
- `DiatomRecipe { atom_a, atom_b, l: OrbitalRecipe }` (still `cc_system`'s `OrbitalRecipe`),
  `is_homonuclear`; aliases `SpinSTot`, `SpinITot`, `SpinFTot`; `homo_nuclear_symmetry(S, I, l)`.
- `Atom { A, B }` with private reduced elements of one atom's spin in a coupled pair / in `F`
  (`red_spin_in_pair`, `red_s_in_f`, `red_i_in_f`), shared by all coupled representations.
- `DiatomStructure` (trait) — `push`, `projection`, `l` (block key), `hifi(Atom)`,
  `zeeman_e(Atom)`, `zeeman_n(Atom)`.
- `AtomPair<A: AtomStructure> { atom_a, atom_b, l }` (delegates; `atom(Atom)`), aliases
  `UncoupledDiatom`, `CoupledFDiatom`; `CoupledSIDiatom { s_tot, i_tot, l }` (+
  `spin_projector(S)`, `second_order_so()`), `CoupledFTotDiatom { f_tot, l }`, `CoupledDiatom
  { fl_tot }` (all `m_l` always); the last three have `allowed_for_identical_atoms(labels)`.
- Tests: states, identical-atom counts, equal spectra of all five (8.7e-15 relative), and
  `previous_operators` — matrices equal to `diatom_operators` ones (≤ 1e-15; goes with the old
  API in RM-1 6f).
- `spin_spin_curve(second_order_so: Option<&Interactions>)` — `−α²/r³` plus the optional curve
  (radial part of `second_order_so`); also used by the old `SpinRotationSpec`.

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
  i_rb, tram`, as the old basis), `projection`, `l` (block key); operators `rot_energy` (`n²`),
  `rot_energy_distortion` (`−n⁴`), `spin_e_rot`, `spin_n_rot(atom)`, `aniso_hifi(atom)`,
  `pes_legendre_component(λ, S)` (spin projector × `P_λ`), `second_order_so`.
- Tests: states, rotation and spin–rotation spectra, `λ = 0` projectors sum to 1, and
  `previous_operators` — all matrices equal to `rotor_atom_basis` ones (≤ 1e-15; goes in 6f).

### `src/atom_basis.rs`
- Re-exports `AtomRecipe`, `TwiceSpin` from `atom`.
- `UncoupledAtomBasis { s, i }` — `|s m_s>|i m_i>`; `filter(f)`.
- `CoupledAtomBasis { f }` — `|(s i) f m_f>`; `filter(f)`.
- `TwiceSpin` = `SpinPair<HalfU32, HalfU32>`.

### `src/atom_operators.rs`
- Param-id aliases (crate-private): `CouplingId` (energy), `BFieldId`, `GFactorId`.
- `ELECTRON_G_FACTOR`, `electron_g_e()`.
- `AtomParams { a_hifi, g_e, g_n }` (`Parameters`, `GraphParameters` → `AtomParamsInputs`,
  `PartialEq`, serde).
- `CouplingSpec<F>` (`OperatorSpec`) — fixed matrix closure, factor = one energy parameter.
- `ZeemanSpec<F>` (`OperatorSpec`) — fixed matrix closure, factor = `B · g`.
- `UncoupledAtomBasis`/`CoupledAtomBasis` methods `hifi(a)`, `zeeman_e`, `zeeman_n`.

### `src/diatom_basis.rs`
- Re-exports `DiatomRecipe`, `homo_nuclear_symmetry`, spin aliases from `diatom`.
- Bases (each pushes subspaces, has `filter`):
  - `UncoupledDiatomBasis` — `|s1 m>|i1 m>|s2 m>|i2 m>|l m_l>`.
  - `CoupledFDiatomBasis` — `|f1 m>|f2 m>|l m_l>`.
  - `CoupledSIDiatomBasis` — `|(s1 s2) S M>|(i1 i2) I M>|l m_l>`.
  - `CoupledFTotDiatomBasis` — `|((s1 s2) S, (i1 i2) I) F M>|l m_l>`.
  - `CoupledDiatomBasis` — `|(F, l) F_l M>`; always all `m_l`; no `OrbitalBasis`, so callers
    use `OrbitalBasisElements::new`/`new_implicit`.
- `filter_homo_nuclear_symmetry()` on the last three.

### `src/diatom_operators.rs`
- `SpinRotationSpec<Mask>` (`PotentialSpec`) — `−α²/r³` plus optional second-order SO curve.
- `CoupledSIDiatomBasis`: `hifi_a/b`, `zeeman_e_a/b`, `zeeman_n_a/b`, `second_order_so()`.
- `CoupledFTotDiatomBasis`, `CoupledDiatomBasis`: `hifi_a/b`, `zeeman_e_a/b`, `zeeman_n_a/b`.
- `tests` — all five diatom bases give the same asymptotic eigenvalues.

### `src/tram_basis.rs`
- Re-exports `AngularCoupled`, `TRAMRecipe`, `TotalRotationRecipe` from `tram`.
- `TRAMBasis { tram: BasisId<AngularCoupled> }` — `|(n l) N M_N>` from `TRAMRecipe::basis`.

### `src/rotor_atom_basis.rs`
- Re-exports `RotorRecipe` from `rotor_atom`; `TRAMRotorAtomBasisRecipe { rotor, atom, tram,
  projection, l_parity }` (`projection`/`l_parity` are read by `cc_problems`).
- `TRAMRotorAtomBasis { tram, atom, s_r, rotor_a, rotor_b }`; `filter`.
- Operator specs: `rot_energy`, `rot_energy_distortion`, `spin_e_rot`, `spin_n_a_rot`,
  `spin_n_b_rot`, `aniso_hifi_a/b`.
- Potential maskings: `pes_polarization_legendre_component(λ, S)`, `second_order_so()`.
- Private helpers `spin_rot`, `aniso_hifi`.

### `src/operator_mel.rs`
- Matrix-element helpers: `dot_coupled`, `spin_sum_projection_uncoupled`,
  `spin_projection_term_coupled`.
- Legacy hand-expanded TRAM elements, unused and not to be used as references (ATOM-5):
  `percival_coef`, `percival_coef_tram_mel`, `singlet/triplet_projection_uncoupled`,
  `spin_rot_tram_mel`, `aniso_hifi_tram_mel`, `dipole_dipole_tram_mel`, and their helpers
  `p1_factor`, `p3_factor`, `spin_phase_factor`.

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
- `PecPolarizationSpec<Mask>` (`PotentialSpec`) — scaled curve for one `S` via `scaled_curve`.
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
- `PesPolarizationSpec<Mask>` (`PotentialSpec`) — scaled curve for one `(S, λ)` via
  `scaled_component`.
- `PesPolarizationScaling` (input record) → `into_pes_scaling`.

## Conventions and invariants

- Operator closures capture only `BasisId`s and compute matrix elements for any
  `BasisElementsRef` block; the numeric prefactor comes from the registry via
  `OperatorSpec::coupling`.
- New operators are composed from `spin_algebra::ops` theorem factors.
- Zeeman matrices are `−m`-type (`H_Z = −g μ B m`, `g` carrying its sign).
- Scalars are converted with `atomic_units::units_converter()` at build time; curves are in
  hartree and bohr.
- Equivalence of bases is tested by comparing asymptotic eigenvalues, not matrices.
