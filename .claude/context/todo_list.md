# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code.
Missing documentation is not tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **unit_systems** `src/quantities.rs:232-253` — `Power::to_unit_system_logic` cannot parse a
  parenthesised fractional exponent: `"bohr^(-1/2)"` is trimmed to `"bohr^(-1/2"`, the numerator
  `"(-1"` fails to parse → panic. Only `"bohr^-1/2"` works, yet `Power`'s `Debug` prints the
  parenthesised form. Affects input of `Scalar<Power<Length, -1, 2>>`/`<-3, 2>`. (found: b4dcc23)
- [ ] **unit_systems** `src/quantities.rs:148,190,240-255,363,375` — malformed or unknown unit
  strings panic instead of returning an error. These strings come from user input (JSON); the
  schema restricts unit names only for registered quantities, so compound quantities
  (`Inv<Length>`, `Power<…>`) accept any string and crash the run on a typo. Consider `Result`.
  (found: b4dcc23)
- [ ] **unit_systems** `src/quantities.rs:298` — possible: `Scalar::in_unit_system` returns `0.0`
  before resolving the unit, so an invalid unit is silently accepted when the value is 0 but
  panics for any other value. Confirm whether the short-circuit is intentional. (found: b4dcc23)
- [ ] **cc_matrix_utils** `src/faer.rs:240-265` — `inverse_lblt_inplace_nodes` miscounts negative
  eigenvalues. faer stores a 2×2 block at `k` as `subdiag[k] = b`, `subdiag[k+1] = 0`, but the
  `else if block` branch uses the current `s` (= 0), not `b`. The second diagonal entry is counted
  both by `s == 0 && d < 0` and by the block test. `block` is never reset, so every later entry goes
  through the block branch with a stale `a`. Currently unused, but `pub`. (found: 3eb8131)
- [ ] **cc_matrix_utils** `src/faer.rs:117-120,149-152,201-204` — possible unsoundness: an
  `&mut [usize]` is built with `from_raw_parts_mut` over uninitialised `MaybeUninit<usize>` memory.
  A reference to uninitialised integers is UB under current rules, even if faer only writes to it.
  `stack.make_raw::<usize>(dim)` (dyn-stack 0.13, `Pod`) gives an initialised slice without
  `unsafe`. (found: 3eb8131)
- [ ] **cc_matrix_utils** `src/faer.rs:283,312` — possible numerical issue: the propagators invert
  symmetric *indefinite* matrices (open and closed channels) with unpivoted LDLᵀ. Without
  pivoting, LDLᵀ is not backward-stable for indefinite matrices, and a (near-)zero pivot panics.
  Pivoted LBLᵀ exists but is unused because it was not faster. To confirm: compare
  LDLᵀ and LBLᵀ inverse residuals near channel thresholds / avoided crossings. (found: 3eb8131)
- [ ] **cc_qol_utils** `src/hash_vec.rs:71` — `HashVec::extend_sep` sets `index_start =
  values.len()` instead of `self.vec.len()`. On an empty `HashVec`, `extend_sep(["a","b"], [1, 2])`
  maps `a→2, b→3` while `vec.len() == 2`, so indexing panics. Duplicate keys also leave stale
  values in `vec`. Currently unused. (found: 3eb8131)
- [ ] **cc_qol_utils** `src/hash_vec.rs:30` — possible: `HashVec::from_hashmap` takes its order from
  `HashMap` iteration, which is randomised per process. `cc_system` sums operator terms over `.vec`
  (`cc_system/src/lib.rs:84`), so results may differ in the last bits between runs. To confirm:
  run the same input twice and compare outputs bitwise. A sorted or `BTreeMap`/`IndexMap` source
  would make it deterministic. (found: 3eb8131)
- [ ] **cc_qol_utils** `src/saving.rs:59-76` — if the writer thread fails (I/O error), it drops the
  receiver. The next `send` then panics with an opaque `SendError`, and the real I/O error is only
  printed by `Drop` during unwinding. Under the proposed policy, `send` should return a `Result`
  that carries the thread's error. (found: 3eb8131)
- [ ] **hilbert_space** `src/matrix_elements.rs:33-41` — unsound: `get_mel` is a safe `pub fn`
  that returns a closure using `get_unchecked(i)`, `get_unchecked(j)` and
  `get_unchecked(index)`. Calling it with `i >= elements.len()`, or on a `BasisElementsRef` whose
  `elements_indices` come from another basis (the fields are `pub`), is UB from safe code. Either
  use checked indexing (and measure the cost) or make the function private/`unsafe` with a
  documented contract. (found: 3eb8131)
- [ ] **cc_propagator** `src/single_channel/numerov.rs:46-47`, `src/multi_channel/numerov.rs:81-92`
  — the initial Numerov ratios come from a first-order Taylor step
  (`(psi + psi' dr) / psi`), which admixes the irregular solution with relative amplitude
  `~ k dr / 2` (≈ 2.5 % for `k = 5`, `dr = 1e-2`). `sol` also uses the forward ratio
  `psi(r + dr) / psi(r)` where `F(r) / F(r - dr)` is expected. Only harmless when `dr` is tiny
  (tests use 1e-4/1e-5). Seen as an off-diagonal error of 2e-4 in
  `test_multi_chan_numerov_inwards`. (found: 4eeed5f)
- [ ] **cc_propagator** `src/single_channel/airy.rs:387,414,449,486,520,556` — the
  "possibly inaccurate" warnings check `series.len() == n_max`, but these series can hold
  `n_max + 1` terms, so the warning does not fire when the series is exhausted (only
  `power_expansion_at_one` is right). (found: 4eeed5f)
- [ ] **hilbert_space** `src/operator.rs:123-129` — `cast_variants!` expands to
  `cast_variant!($args, $states)`, but `$states` is not a macro variable (the pattern binds
  `$type`), so any use fails to compile. Unused; fix or remove. (found: 3eb8131)
- [ ] **coupled_chan** `src/coupling.rs:364-374,382-394`, `src/coupling/composite.rs:7-17` —
  possible: `CollisionWMatrix::new` accepts a coupling of size 0 ("no coupling"), but `size()`
  and `id` use the coupling's size, so the `W` matrix is 0×0 instead of the asymptote's size.
  `cc_system::System::coupling` returns an empty `Composite` when every potential mask is zero
  (`cc_system/src/lib.rs:101-110`). In addition, `Composite::value_inplace` with no components
  does not zero the target matrix, unlike the trait default. (found: ee97779)
- [ ] **single_chan** `src/interaction.rs:58-89` — `Pair`/`Composite::asymptote_dep` compare with
  the partial order, where `Other`/`Unknown` are incomparable: `Pair(Const, Unknown)` and a
  `Composite` containing an `Unknown` component report `Const`, so `scattering_suitable`
  accepts them. (found: ee97779)
- [ ] **single_chan** `src/interaction/scaled.rs:31-46` — possible: for negative scaling,
  `ExpVanishing` and `PowerLawVanishing` map to `Growing`, although `-V` vanishes like `V`.
  Confirm what `Growing` is meant to describe. (found: ee97779)
- [ ] **single_chan** `src/interaction/dispersion.rs:30-35` — `PowerLaw::asymptote_dep` casts
  `-n` to `u8`; for `n < -255` it wraps (`n = -256` gives `PowerLawVanishing(0)`). The
  `i32::MIN..-255` arm repeats the cast instead of saturating. (found: ee97779)
- [ ] **single_chan** `src/interaction.rs:23-47` — possible: `PartialOrd for AsymptoteDep` is not
  consistent with the derived `PartialEq`: `PowerLawVanishing(0)` and `Growing` compare `Equal`
  but are not `==`. (found: ee97779)
- [ ] **coupled_chan** `src/coupling/composite.rs:38-40`, `src/coupling/diagonal.rs:57-59` —
  `RCoupling::asymptote_dep` is `todo!()` for `Composite` and `Diagonal`; nothing calls it
  outside the crate today, but any caller panics. (found: ee97779)
- [ ] **atomic_systems** `src/lib.rs:31` — `HalfI32Scheme` (schema of signed projections) has
  `range(min = 0)`, so the JSON schema rejects negative `projection` values
  (`rotor_atom_basis.rs:82`, `cc_problems` `diatom_in_b_field.rs:77`). (found: ee97779)
- [ ] **atomic_systems** `src/operator_mel.rs:200` — `dipole_dipole_tram_mel` uses
  `wigner_3j(n_tot.bra.s, 2, n_tot.bra.s, …)` for the Wigner–Eckart factor of `N_tot`, which must
  be `(N' 2 N; −M' q M)`. Elements with `N' ≠ N` (the dipolar term couples `l` to `l ± 2` and
  so changes `N`) are wrong; `aniso_hifi_tram_mel` has the correct `ket.s`. The function is
  currently unused. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/bound_states.rs:633,669` — `bound_mismatch` and
  `bound_wave` build the inward boundary from `input.boundaries.0`; `boundaries.1` is never
  used. Same in `cc_problems` `single_chan.rs:729-730,761-762`. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/bound_states.rs:565` — `bisection_search` looks for
  the upper bracket with `.skip(node_index + 1)` (Brent uses `.skip(node_index)`, and
  `upper_bounds[k]` brackets state `k`). For the last state in range the iterator is empty and
  `.unwrap()` panics; for others a looser bracket is used. Same in `cc_problems`
  `single_chan.rs:662`. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/dependence.rs:140-146` — the `sort_by` comparator is
  not a total order (`(CalcChange, CalcChange)` → `Greater`, `(BasisChange, BasisChange)` →
  `Less`). Since Rust 1.81 `sort_by` may panic on such comparators; a key-based
  `sort_by_key` on the variant rank would be stable and valid. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/dependence.rs:423-432` — integer `num_linspace`
  truncates the step (`0..=10`, `n = 4` gives `0, 3, 6, 9`, never `end`), and when
  `|step| < 1` it counts upwards from `start` even for decreasing ranges. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/scattering.rs:506-518` — possible: `VanishingWkb` sets
  the derivative to `±√max(W, 0)`. Scattering asserts all channels closed (`W < 0`) at `r_min`,
  so the boundary log-derivative is always `0`; the decaying WKB solution has `±√(−W)`. Same in
  `cc_problems` `single_chan.rs:876-877`. Effect may be small because closed channels forget
  the initial log-derivative. (found: ee97779)
- [ ] **cc_calculations** `src/potential_scalings.rs:61-71` — possible: setting a PEC scaling
  inserts a fresh `PecScaling::new(value, type)`, resetting the other scaling types of that
  configuration to 1 (e.g. a `short_range` grid over a configuration with a fixed `long_range`
  scaling loses the latter). Lines 64-65 then re-apply the same value. (found: ee97779)
- [ ] **cc_calculations** `src/calculations/resonances.rs:123-157` — possible: the dependant
  modifier is applied to `bound_input` only; if it is a calc-input change (e.g. `energy`), the
  scattering evaluations do not see it. Works only for dependants that change the `System`.
  (found: ee97779)

## Style / structure

- [ ] **workspace** — error handling is inconsistent; a policy is proposed in `workspace.md`
  ("Error handling policy") and awaits the author's decision. Once decided, apply crate by crate,
  starting with `unit_systems`. (found: b4dcc23)
- [ ] **unit_systems** — make it a standalone crate: move the `JsonSchema` impl for `Scalar` out
  of `atomic_units` (no dependency on the global converter; `schemars` feature independent of
  `au`), and give unit parsing/lookup a `Result`-based API with a typed error (panicking
  wrappers optional). Supersedes the panic entry under Logic once done. (found: b4dcc23)

- [ ] **cc_math_utils** `src/lib.rs:8` — `interpolations` is gated behind feature `faer` but does not
  use `faer`, and no crate enables that feature, so the module is never compiled or tested
  (its tests only run with `--features faer`). (found: b4dcc23)
- [ ] **cc_math_utils** `src/airy.rs` (`test_airy`) — reference literals trigger clippy
  `excessive_precision`. (found: a2351d8)
- [ ] **unit_systems** `src/atomic_units.rs:57,68,96` — constants duplicated as literals instead of
  using `CODATA_2022`: eV (= `elementary_charge`), `m_e` (= `electron_mass`), speed of light in the
  Debye. `hartree` and `bohr` literals could likewise come from `ATOMIC_UNITS_TABLE`/its derivation
  so all units share one constant set. (found: b4dcc23)
- [ ] **unit_systems** `src/lib.rs:59-82` — `Default for UnitSystemTable` duplicates `SI_TABLE`;
  could return `SI_TABLE`. (found: b4dcc23)
- [ ] **unit_systems** `src/dimension.rs:42-43` — `DIMENSIONLESS` and `ONE` are identical constants;
  keep one (or make one an alias with a doc note). (found: b4dcc23)
- [ ] **unit_systems** `src/dimension.rs:21-39` — `Debug` and `Display` for `Dimension` repeat the
  same format; `Debug` could delegate to `Display`. (found: b4dcc23)
- [ ] **unit_systems** `src/lib.rs:20-40` — field comments of `UnitSystemTable` ("mass of 1
  kilogram") describe the opposite of what is stored (SI size of the system's base unit, e.g.
  `m_e` in kg). Misleading for anyone defining a new table. (found: b4dcc23)
- [ ] **unit_systems** `src/atomic_units.rs:114` — possible: `UNITS_CONVERTER` is wrapped in
  `RwLock` but nothing in the workspace writes to it; if runtime switching of the target system
  is not planned, a plain `LazyLock<UnitsConverter>` avoids lock handling. (found: b4dcc23)
- [ ] **cc_matrix_utils** `src/faer.rs:136-335` — `inverse_lblt_inplace`/`_nodes` and
  `inverse_ldlt_inplace`/`_nodes` are near-copies (only the node count differs), and the
  "copy lower to upper triangle" loop appears four times. Each `_nodes` variant could call a shared
  factor+inverse helper. (found: 3eb8131)
- [ ] **cc_matrix_utils** `src/faer.rs:284,313,340,44` — failed factorisations/EVDs panic. The
  messages are inconsistent (one drops the faer error, `self_adjoint_evd_inplace` uses bare
  `unwrap`). Under the proposed policy these are numerical outcomes and would return `Result`.
  (found: 3eb8131)
- [ ] **cc_matrix_utils** `src/faer.rs:50-60` — `get_ldlt_inverse_buffer` reserves `2 * size`
  `usize` for permutations that LDLᵀ never uses; harmless over-allocation. (found: 3eb8131)
- [ ] **cc_matrix_utils** — `nalgebra`/`ndarray` modules are never enabled by any crate and there
  are no tests, so they are only compiled with `--all-features`. Consider a CI/`cargo hack` check
  until the backend-trait design is settled. (found: 3eb8131)
- [ ] **cc_qol_utils** — legacy, unused public items: `problem_selector` module (`get_args`,
  `ProblemSelector`, `problems_impl!`), `make_cache!`/`cache_function!`, `params::Params`,
  `PotentialLoader`, `saving::DatFormat`, `HashVec::extend_sep`. Candidates for removal, at the
  author's discretion. (found: 3eb8131)
- [ ] **cc_problems**, **coupled_chan_cli** `Cargo.toml` — `cc_qol_utils` is a declared dependency but
  is not used in either crate. (found: 3eb8131)
- [ ] **cc_qol_utils** `src/hash_vec.rs:7-10` — `map` and `vec` are `pub`, so callers can break the
  index invariant; `cc_system` relies on `.vec` directly. Consider accessor methods
  (`values()`, `values_mut()`, `iter()`). (found: 3eb8131)
- [ ] **cc_qol_utils** `src/hash_vec.rs:29` — the `impl` block bounds `Key: Clone + Debug`, which
  only `mapped` (Clone) needs; `insert`/`extend` don't. `extend_sep` calls `.into_iter()` on an
  iterator a second time (line 73). (found: 3eb8131)
- [ ] **cc_qol_utils** `src/saving.rs:52,82-84,42` — `path.to_str().unwrap()` panics on non-UTF-8
  paths (use `path.display()`). `if let Some(tx) = self.tx.take() { drop(tx) }` could be
  `self.tx.take();`. The `exists()` check before `create_dir_all` is redundant. (found: 3eb8131)
- [ ] **cc_qol_utils** `src/saving.rs:131-180` — the three `DatFormat` impls repeat the same
  comma-joining loop; a shared helper over an iterator would cover all three. (found: 3eb8131)
- [ ] **hilbert_space** `src/matrix_elements.rs:437` — `test_transform_faer` uses `faer` but lacks
  `#[cfg(feature = "faer")]`, so `cargo test -p hilbert_space` without features fails with
  "unresolved import `faer`". (found: 3eb8131)
- [ ] **hilbert_space** `src/space.rs:246-336` — `BasisElements` and `BasisElementsRef` duplicate
  `len`/`is_empty`/`indices_iter` and both `Index` impls (the author's `todo!` notes it). The owned
  impls could delegate to `self.as_ref()`. `Display` and `Debug` for `BasisElements`
  (`338-362`) are also near-copies. (found: 3eb8131)
- [ ] **hilbert_space** `src/space.rs:138-180` — `get_basis` and `get_filtered_basis` build the same
  `BasisElementIter`; `get_basis` could be `get_filtered_basis(|_| true)` or share a constructor.
  Both clone the whole `SpaceBasis` into the result. (found: 3eb8131)
- [ ] **hilbert_space** `src/space.rs:82-92` — `SubspaceBasisOf::new` assigns `BasisId::new(0)`,
  and `forget` is public. Calling `forget` before `push_subspace` yields a valid-looking id `0` that
  points to whatever subspace was pushed first. Consider making `forget` private or the id
  `Option`. (found: 3eb8131)
- [ ] **hilbert_space** — unused public items: `into_variant`, `cast_variants!` (broken),
  `Operator::transform`/`transform_rev`, `operator_transform_mel!` (tests only), `indices_iter`.
  (found: 3eb8131)
- [ ] **hilbert_space** `Cargo.toml` — `dyn-clone = "1.0"` is declared directly although it is a
  workspace dependency (`cc_qol_utils` uses `workspace = true`). `downcast-rs = "2.0"` is
  duplicated in both crates instead of going through `[workspace.dependencies]`. (found: 3eb8131)
- [ ] **spin_algebra** `src/lib.rs:172-211` — `spin!` is not hygienic: the recursive arms call
  `spin!` instead of `$crate::spin!`, and lines 176/184/190 use a bare `Spin::new`. Nested forms
  only compile where both `spin` and `Spin` are imported. (found: 3eb8131)
- [ ] **spin_algebra** `src/lib.rs:326,363` — `test_summed_spins` compares through `zip`, so it
  still passes if the generated basis is shorter than `expected`. Assert the lengths first.
  `ops.rs` tests use exact `assert_eq!` on floats; `assert_approx_eq!` would be more robust.
  (found: 3eb8131)
- [ ] **spin_algebra** `src/lib.rs:215-271` — `get_spin_basis` duplicates `get_spin_basis_iter`
  (could be `.collect()` of it). `get_summed_spin_basis` and `get_spin_pair_magnitudes` repeat the
  `|s1-s2|..=s1+s2` range logic. (found: 3eb8131)
- [ ] **cc_propagator** — duplication: the `Direction` → signed `dr` match is in all 7
  constructors (could be a `Boundary` method); `step`/`propagate_to` repeat the back-transform
  to the diabatic basis in `quasiadiabatic_log_derivative.rs:147-191` and `airy.rs:116-160`;
  `new`/`from_log_derivative` repeat setup; `QuasiAdiabaticLogDerivative::step_r_target`
  (`117-127`) reimplements `local_wavelength`. (found: 4eeed5f)
- [ ] **cc_propagator** `src/single_channel/airy.rs:347-565` — the series helpers allocate a
  `Vec` per call (several per step, in every channel for the multi-channel Airy) and warn with
  `println!` from a library. The four odd/even series are near-copies. (found: 4eeed5f)
- [ ] **cc_propagator** `src/single_channel/airy.rs:2,22-23`, `src/multi_channel/airy.rs:1,43-44` —
  `SQRT_3`/`FRAC_1_SQRT_3` are defined in both files (the multi-channel one already imports
  `get_imbeddings` from the single-channel module, so it could import these too), and
  `use std::f64;` is redundant (the primitive's methods resolve without it). (found: 4eeed5f)
- [ ] **cc_propagator** — unused/over-exposed items: `PropagatorWatcher` (unused),
  `AiryLogDerivativeStep` is `pub` but internal. The diagonal helpers shared by three
  propagators live in `diabatic_log_derivative.rs`; `multi_channel.rs` would fit better.
  `average_wave_length` in `multi_channel/airy.rs:354` holds a wave vector. (found: 4eeed5f)
- [ ] **coupled_chan** `src/s_matrix.rs:58-156,158-260` — `from_log_deriv` and `from_ratio`
  duplicate the open/closed classification, momenta, reduction of `K` to the open–open block,
  `S` construction and entrance lookup; only the matching functions differ. (found: ee97779)
- [ ] **coupled_chan** `src/lib.rs:14-22` — `transform`/`transform_rev` duplicate
  `hilbert_space::Operator::transform`/`transform_rev`. (found: ee97779)
- [ ] **single_chan** — style: `lenard_jones` misspells Lennard-Jones
  (`interaction/dispersion.rs:101`); `RedCentrifugal` is `pub` with a private field and no
  constructor (`interaction.rs:102`); `MorseLongRangeBuilder::build` unwraps `p`, `q`, `r_ref`, so
  forgetting `set_params` panics without a message (`interaction/morse_long_range.rs:57-60`).
  (found: ee97779)
- [ ] **cc_derive** `src/lib.rs` — `cc_problems_path` resolves `cc_system`, not `cc_problems`;
  `is_nested` discards `parse_nested_meta` errors, so a typo like `#[parameter(nestd)]` is
  silently treated as a plain field; a missing `cc_system` dependency panics instead of
  emitting `compile_error!`. (found: ee97779)
- [ ] **atomic_systems** `src/interactions.rs:340-349` — the `Spline` scaling asserts have swapped
  messages (the `long_range` check says "short range" and vice versa). (found: ee97779)
- [ ] **atomic_systems** — style: `operator_mel.rs` closed-form TRAM elements (`percival_coef*`,
  `*_tram_mel`, `singlet/triplet_projection_uncoupled`) are unused, and `percival_coef` /
  `percival_coef_tram_mel` duplicate each other; `diatom_operators.rs` repeats the Zeeman/hifi
  closures per basis with only subsystem selectors changing; `CoupledDiatomBasis::new` warns with
  `println!` from a library (`diatom_basis.rs:222`); `Analytic` derives `Parameters` without
  needing it (`interactions.rs:90`); `SpinRotationSpec` builds the spin–spin dipolar + second-order
  SO curve, so the name does not match. (found: ee97779)
- [ ] **cc_calculations** — style: `src/calculations/modifications.rs:324-326` builds a `Scalar`
  and discards it (no-op); the "rebuild `System` after basis change" code appears in
  `ModifyParam::modify` and twice in `dependence.rs:155,166`; `ParallelExecutor::par_execute`
  prints per-item errors and always returns `Ok`; `DependenceCalc::run` prints the basis with
  `println!`; `brent_search`/`bisection_search` share the bracket-update block
  (`bound_states.rs`); `GridParams::validate_grid` repeats the key lookup per variant
  (`if let None = …find` instead of `contains_key`); `PesPolarizationScalingMod` repeats the
  update block for the single and all-configuration cases. (found: ee97779)
- [ ] **cc_problems** — duplication: `single_chan.rs` re-implements the bound-state search
  (`BoundStateCalc`, `brent_search`, `bisection_search`, `bound_mismatch`, `bound_wave`,
  `WaveFunction`) and the boundary/propagator enums of `cc_calculations` for the single-channel
  `WFunction`; `*_params_search_mods` are identical to `*_params_mods` in both
  `diatom_in_b_field.rs` and `rotor_atom_in_b_field.rs`; the two B-field problems repeat the
  same six calc constructors. (found: ee97779)
- [ ] **coupled_chan_cli** — style: `parse_input` panics (`unwrap`/`panic!`) although callers
  return `anyhow::Result` (`src/problem.rs:82-96`); `merge` duplicates `merge_inplace`;
  `ProgramInput` mirrors `ProblemInput` without the worker fields; the `--plugin` argument is
  unused; `SchemeArgs` field docs both say "input file path" (`src/scheme.rs`); `clebsch-gordan`
  and `coupled_chan` are declared dependencies but unused. (found: ee97779)
