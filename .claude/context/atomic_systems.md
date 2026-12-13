<!-- synced: ee97779 -->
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
- `Parity` (serde enum, default `Even`) — `All`/`Even`/`Odd`, used by `TRAMRecipe`.
- `HalfU32Scheme`, `HalfI32Scheme` — schema-only stand-ins for `HalfU32`/`HalfI32` fields
  (`multipleOf 0.5`, `min 0`).

### `src/atom_basis.rs`
- `AtomRecipe { name, s, i }` — atoms with equal recipes are treated as identical
  (`DiatomRecipe::is_homonuclear`).
- `UncoupledAtomBasis { s, i }` — pushes `|s m_s>|i m_i>`; `filter(f)`.
- `CoupledAtomBasis { f }` — pushes `|(s i) f m_f>`; `filter(f)`.
- `TwiceSpin` = `SpinPair<HalfU32, HalfU32>`.

### `src/atom_operators.rs`
- Param-id aliases (crate-private): `CouplingId` (energy), `BFieldId`, `GFactorId`.
- `ELECTRON_G_FACTOR` (−2.0023…, μ_B units), `electron_g_e()`.
- `AtomParams { a_hifi, g_e, g_n }` (`Parameters`, serde) — default `g_e` is the free-electron
  value.
- `CouplingSpec<F>` (`OperatorSpec`) — fixed matrix closure, factor = one energy parameter.
- `ZeemanSpec<F>` (`OperatorSpec`) — fixed matrix closure, factor = `B · g`.
- `UncoupledAtomBasis`/`CoupledAtomBasis` methods `hifi(a)` (`s·i`), `zeeman_e`, `zeeman_n`
  (matrix `-m`, coupled form via Wigner–Eckart).

### `src/diatom_basis.rs`
- `DiatomRecipe { atom_a, atom_b, l: OrbitalRecipe }`, `is_homonuclear`.
- Bases (each pushes subspaces, has `filter`):
  - `UncoupledDiatomBasis` — `|s1 m>|i1 m>|s2 m>|i2 m>|l m_l>` (atom fields reuse atom ops).
  - `CoupledFDiatomBasis` — `|f1 m>|f2 m>|l m_l>`.
  - `CoupledSIDiatomBasis` — `|(s1 s2) S M>|(i1 i2) I M>|l m_l>`.
  - `CoupledFTotDiatomBasis` — `|((s1 s2) S, (i1 i2) I) F M>|l m_l>`.
  - `CoupledDiatomBasis` — `|(F, l) F_l M>`; always all `m_l` (prints a warning otherwise); no
    `OrbitalBasis`, so callers use `OrbitalBasisElements::new`/`new_implicit`.
- `filter_homo_nuclear_symmetry()` on the last three; `homo_nuclear_symmetry(S, I, l)` keeps
  states with parity `(-1)^(l + s_max + i_max − S − I)` matching the atoms' boson/fermion type
  (asserts identical atoms).
- Aliases `SpinSTot`, `SpinITot`, `SpinFTot`.

### `src/diatom_operators.rs`
- `SpinRotationSpec<Mask>` (`PotentialSpec`) — curve = `−α²/r³` plus optional second-order SO
  curve (`TypedParamId<Option<Interactions>>`); masking from `second_order_so()`.
- `CoupledSIDiatomBasis`: `hifi_a/b`, `zeeman_e_a/b`, `zeeman_n_a/b`, `second_order_so()`
  (rank-2 `[s1⊗s2]² · C²(l)` masking).
- `CoupledFTotDiatomBasis`, `CoupledDiatomBasis`: `hifi_a/b`, `zeeman_e_a/b`, `zeeman_n_a/b`.
- Test: all five bases give the same asymptotic eigenvalues.

### `src/tram_basis.rs`
- `TRAMRecipe { n_max, l_max, n_tot: TotalRotationRecipe, parity }`.
- `TotalRotationRecipe` — `Single`, `SingleWithProjection`, `UpTo`, `UpToAllProjections`;
  `max_value()`.
- `TRAMBasis { tram: BasisId<AngularCoupled> }` — `|(n l) N M_N>`; `basis(recipe)` enumerates
  with triangle and parity (`n + l`) constraints. `AngularCoupled = SpinPair<u32, u32>`.

### `src/rotor_atom_basis.rs`
- `RotorRecipe { name, s, i_a, i_b }`, `TRAMRotorAtomBasisRecipe { rotor, atom, tram,
  projection, l_parity }` (`projection`/`l_parity` are read by `cc_problems`).
- `TRAMRotorAtomBasis { tram, atom, s_r, rotor_a, rotor_b }` — `rotor_a/b` share `s_r` with
  their own nuclear spin. `filter`.
- Operator specs: `rot_energy` (`N(N+1)`), `rot_energy_distortion` (`−N²(N+1)²`), `spin_e_rot`,
  `spin_n_a_rot`, `spin_n_b_rot`, `aniso_hifi_a/b`.
- Potential maskings: `pes_polarization_legendre_component(λ, S)` (spin-S projector ·
  `P_λ` coupling), `second_order_so()`.
- Private helpers `spin_rot`, `aniso_hifi`.

### `src/operator_mel.rs`
- Matrix-element helpers: `dot_coupled` (`s1·s2` in coupled basis),
  `spin_sum_projection_uncoupled` (projector on total spin), `spin_projection_term_coupled`,
  `p1_factor`, `p3_factor`, `spin_phase_factor`.
- Older hand-expanded TRAM elements (explicit phases and Wigner products), not used in the
  workspace and not to be used as references: `percival_coef`, `percival_coef_tram_mel`,
  `singlet/triplet_projection_uncoupled`, `spin_rot_tram_mel`, `aniso_hifi_tram_mel`,
  `dipole_dipole_tram_mel`; `p1_factor`, `p3_factor`, `spin_phase_factor` serve only them.
  Current operators are composed from `spin_algebra::ops` theorem factors.

### `src/interactions.rs`
- Serde curve components → `coupled_chan` interactions: `C_N` (`d (r_e/r)^n`), `Exp`,
  `Analytic` (sums of both), `LenardJones`, `MorseLongRange` (→ `MorseLongRangeBuilder`),
  `Spline` (reads a JSON file with units; panics on I/O/parse errors).
- `Interactions` (enum) — `Null`, the above, `Transition { near, far, r_start_switch,
  r_end_switch, switching }`, `Composite(Vec)`. `interactions()` builds a `DynInteraction`;
  `scaled_interactions(PecScaling)` applies short/long/full scaling (LJ keeps `C6` independent of
  the short-range factor; MLR scales `d0` and tail; `Transition` passes short·full to `near` and
  long·full to `far`; `Analytic`/`Spline` support only `full`, via `Scaled`).
- `SwitchingRegion` (`SinTransition`), `null_interactions()`.
- `SpinConfiguration` — named multiplicities or `Spin(S)`; `PartialEq`/`Hash` via `as_spin()`,
  `get_configurations(max)`, `Display`.

### `src/interactions/pec.rs`
- `PecPolarizations` (`S → Interactions`), `PecPolarizationScalings` (`S → PecScaling`).
- `PecPolarizationSpec<Mask>` (`PotentialSpec`) — curve for one `S` (panics if missing),
  scaled.
- `PecScaling { short_range, long_range, full }` (`ScalingValue`, default 1) with `new`,
  `modify`, `prod_mut`; `PecScalingType`; `PecPolarizationScaling` (input record).

### `src/interactions/pes.rs`
- `PesInteractions` — `LegendreComponents(λ → Interactions)` or `Transition` of two PES;
  `components()`, `legendre_component(λ)` (missing λ → `Null`).
- `PesPolarizations`, `PesPolarizationScalings` (`S → PesScalings`).
- `PesScalings(Vec<PesScaling>)` — `legendre_component(λ)` multiplies all matching scalings
  (`All`, `Isotropic` λ=0, `Anisotropic` λ≠0, `LegendreComponent(λ)`).
- `PesPolarizationSpec<Mask>` (`PotentialSpec`) — one `(S, λ)` curve, scaled.
- `PesPolarizationScaling` (input record) → `into_pes_scaling`.

## Conventions and invariants

- Each operator closure captures only `BasisId`s and computes matrix elements for whatever
  `BasisElementsRef` block it is given; the numeric prefactor comes from the registry via
  `OperatorSpec::coupling`.
- Zeeman matrices are `−m`-type (`H_Z = −g μ B m` with `g` carrying its sign).
- Scalars are converted with `atomic_units::units_converter()` at build time; the curves are in
  hartree and bohr.
- Equivalence of bases is tested by comparing asymptotic eigenvalues, not matrices.
