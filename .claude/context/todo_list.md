# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code.
Missing documentation is not tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **cc_calculations** `src/calculations/modifications.rs:324-326` — `scalar_from_f64_inplace`:
  `if value == 0.0 { Scalar::new(0.0, Q::default(), ""); }` builds a scalar and discards it (no
  assignment, no return), so it does nothing. A scalar whose unit is `""` (allowed for zero inputs,
  e.g. `energy: [0.0, ""]`) then panics on the unit lookup once a nonzero value is set. Probably
  meant `*out = …; return;`, but that still leaves `""` units for nonzero values. (found: 4cdbcd1)
- [ ] **cc_matrix_utils** `src/faer.rs` (`inverse_ldlt_inplace_nodes`) — possible numerical issue: the propagators invert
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
- [ ] **cc_propagator** `src/single_channel/airy.rs:387,414,449,486,520,556` — the
  "possibly inaccurate" warnings check `series.len() == n_max`, but these series can hold
  `n_max + 1` terms, so the warning does not fire when the series is exhausted (only
  `power_expansion_at_one` is right). (found: 4eeed5f)
- [ ] **coupled_chan** `src/coupling.rs:364-374,382-394`, `src/coupling/composite.rs:7-17` —
  possible: `CollisionWMatrix::new` accepts a coupling of size 0 ("no coupling"), but `size()`
  and `id` use the coupling's size, so the `W` matrix is 0×0 instead of the asymptote's size.
  `cc_system::System::coupling` returns an empty `Composite` when every potential mask is zero
  (`cc_system/src/lib.rs:101-110`). In addition, `Composite::value_inplace` with no components
  does not zero the target matrix, unlike the trait default. (found: ee97779)
- [ ] **cc_propagator** — numerical: imbedding-type steps (log-derivative, Airy) lose ~`1e-15 / h`
  relative precision per step, since `y1`, `y4`, `y23 ~ 1/h` cancel in `y4 - y23² / (y + y1)`.
  The global round-off `~ N ε / h` sets an accuracy floor: Airy with `ErrorEstimated` reaches
  ~1e-9 at best (power law `1/r^4`: 5e-11 at tolerance 1e-6, 2e-8 at 1e-10, 5e-7 at 1e-12),
  and a small `dr_min` costs ~`ε / (dr_min |y|)` per initial step. This is worst when starting
  in the long range, where `|y| ~ 1/r` and `W ~ 0`: inward from `r = 30` in `1/r^4`,
  `dr_min = 1e-6` gives 1e-8 (log-derivative) instead of 2e-11 at `dr_min = 1e-4`. Airy
  inward from 30: 3e-7 at `dr_min = 1e-4`, 4e-8 at 1e-3. (The Numerov wavefunction error seen
  there, 1e-5 vs 3e-9, is mostly the doubling bug below; with `f` recomputed it drops to ~2e-7.) Writing the step as the Möbius map
  `(T22 y + T21) / (T12 y + T11)` of the transfer matrix avoids the 1/h terms, but only helps if
  `T21 ~ h W` is computed without the phase-difference cancellation (e.g. series in `dx` for
  small steps). (found: 1ae06b8)
- [ ] **cc_propagator** `src/single_channel/airy.rs:86-90`, `src/multi_channel/airy.rs:269-306` —
  the Airy node count adds at most one node per channel and step (sign of `y + y1`), but the
  method takes steps longer than half a wavelength. `Ai` on `[-6, 1.5]` (3 zeros) with fixed
  steps 1.5 / 2.5 / 7.5 gives 2 / 1 / 0 nodes; error-estimated steps up to 1 miss a zero for
  `W = -2 (r - 7.5)` near `r = 1`. Counting needs the zeros of the reference solutions within
  the step (as in the Alexander–Manolopoulos Airy propagator). The constant-reference
  propagators have the same limit, but their steps are short. Documented by the ignored
  `single_channel::tests::test_airy_node_count_long_steps`. (found: 1ae06b8)
  Related (possible): the two-half-sector steps (`multi_channel/diabatic_log_derivative.rs:260`,
  `quasiadiabatic_log_derivative.rs:295`) eliminate the midpoint through `z^-1 = 2 y14 + ...`
  without counting its negative eigenvalues; `y14 = k cot(k h)` turns negative for `h > λ/4`, so
  for long steps zeros inside a half-sector are missed as well. (found: a64f731)
- [ ] **cc_propagator** `src/single_channel/numerov.rs:178-179`, `src/multi_channel/numerov.rs:251-254`
  — Numerov step doubling rescales `f = 1 + dr² W / 12` as `4 f - 3` instead of recomputing it
  from `W`. Each doubling multiplies the absolute error of `f` by 4, so after doubling from
  `dr_min` the `dr² W / 12` part of `f` keeps the relative error `~ ε / (dr_min² W / 12)` (1e-3
  for `dr_min = 1e-6`, `W = 1`), which enters `U = 12 / f - 10` of the next steps. Measured
  (single channel, `LocalWavelength { dr_max: 1e-2, wave_ratio: 1000 }`, wavefunction error),
  current vs `f` recomputed as `1 + dr² W(r) / 12` (`w_function_buffer`) and
  `1 + dr² W(r - dr) / 12` (one extra evaluation): free wave `k = 1.3`, `dr_min = 1e-8`: 7.8e-4
  vs 6.1e-8; `dr_min = 1e-6`: 4.9e-7 vs 1.1e-9 (`k = 0.3` inwards: 3.6e-6 vs 1.5e-9); `1/r^4`
  from `r = 20` inwards: 6.4e-6 vs 8.3e-8; equal at `dr_min = 1e-4`. Halving (`f / 4 + 0.75`)
  does not amplify. Likely the reported doubling/halving instability. (found: a64f731)
- [ ] **cc_propagator** `src/multi_channel/numerov.rs:204,287-291,308` — possible: the ratio
  `R = F(r) F(r - dr)^-1` is inverted with `inverse_ldlt_inplace`, which reads only the lower
  triangle. `R` is symmetric for the discrete Numerov sequence (conserved discrete Wronskian),
  but the Taylor start (`partial_piv_lu`) and the halving/doubling rescalings
  (`f' f^-1 R f_last f_last'^-1`, `U'^-1 (R + I)`) are symmetric only up to truncation, and the
  next inversion silently drops the asymmetry. Measured for `W = U(r/2) diag(1 + 40 e^-r,
  0.5 - 0.3 e^-r) U(r/2)ᵀ`: relative asymmetry `~ dr^5` after doubling (1.8e-8 at `dr = 0.026`)
  and 1e-7 after halving at `dr = 0.013–0.026`, above the local Numerov error `~ dr^6`. The
  tests do not see it: with a constant rotation `W` and `Y` commute. To confirm the effect on
  the solution: compare with a reference for `r`-dependent coupling (Test coverage entry);
  possible fixes: symmetrise `(R + Rᵀ) / 2` after rescaling, or a general (LU) inverse there.
  Also, for an indefinite `R` (a node of one coupled channel near mid-step) the unpivoted LDLᵀ
  has pivots `~ dr` (see the `cc_matrix_utils` entry). (found: a64f731)
- [ ] **cc_propagator** `src/single_channel/log_derivative.rs:66-70`,
  `src/multi_channel/diabatic_log_derivative.rs:75-99`,
  `src/multi_channel/quasiadiabatic_log_derivative.rs:280-292` — a reference value `W = 0`
  exactly (zero energy where the potential is exactly zero, e.g. truncated or beyond an
  interpolation table) gives `k / tan(k h) = 0 / 0 = NaN`: single-channel `LogDerivative` with
  `W ≡ 0` returns NaN at every step size. The `k → 0` limits are `1/h` (`y14`, `y23`); a
  series in `k² h²` below a threshold would fix it. The Airy propagators do not produce NaN
  there, but `get_imbeddings` (`single_channel/airy.rs:150-153`) replaces `W' = 0` by `1e-30`,
  which for `W = 0` gives `x ~ 1e-10 dr` in the non-asymptotic branch and phase differences
  over `dx ~ 1e-10 dr`: relative error 1.7e-7 / 5.8e-6 / 4.0e-5 for `ψ = 1 + r/2` over
  `[1, 11]` with `dr = 1 / 0.1 / 0.01` (1e-11 for `W = 1e-12`). (found: a64f731)
- [ ] **cc_propagator** `src/single_channel/airy.rs:161` — `get_imbeddings` takes the
  asymptotic branch when `|x| ≥ 20` at the start of the step only, but `airy_x`/`airy_y` expand
  in `dx / x` and assume `|dx / x| ≪ 1`. One step of `W = -r` (exact for any step): `x = -21 →
  -10`: error O(1); `-25 → -12`: 3–5; `-30 → -15`: 1e-4; `-40 → -20`: 3e-4; `21 → 2`, `25 → 5`,
  `-21 → 0 / 5`: inf/NaN; the series print "possibly inaccurate" warnings. Reachable: for
  near-linear `W` the error estimate lets `ErrorEstimated` grow the step to `dr_max`, and
  `dx = α dr` with `α = |W'|^(1/3)` is large where `W'` is. Needs `|x + dx| ≥ 20` with the same
  sign and a bound on `|dx / x|` (otherwise the `eval_airy` branches); shared by the
  multi-channel Airy propagator. (found: a64f731)
- [ ] **cc_propagator** `src/multi_channel.rs:42-51` (`local_wavelength`) — possible: the step
  size of the diabatic propagators and the multi-channel Numerov comes from the largest
  *diagonal* element of `W`, ignoring the coupling: for `W = [[0, c], [c, 0]]` it gives `λ = ∞`
  (step `dr_max`) although the eigenvalues are `±c`. A cheap bound (e.g. the largest Gershgorin
  radius `max_i Σ_j |W_ij|`) would cover it. `partial_cmp(...).unwrap()` panics without
  context on a NaN in `W` (also `quasiadiabatic_log_derivative.rs:124`). (found: a64f731)
- [ ] **cc_propagator** `src/multi_channel/airy.rs:425-439`, `src/step_strategy.rs:131-147` —
  possible: the multi-channel Airy error estimate averages `|W''|` over all channels (and
  normalises by the average wave vector), so one channel with large `W''` among `n` is diluted
  by `1/n` and gets too long steps; the off-diagonal `W'` term uses the maximum. Also the
  tolerance is relative to `k`, so near a threshold (`k → 0`, e.g. zero-energy scattering
  length) `factor = (tolerance k / error)^(1/3) → 0` and steps fall to `dr_min` with the
  round-off cost of the first entry. (found: a64f731)
- [ ] **cc_propagator** `src/single_channel/numerov.rs:121-123,187`, `src/multi_channel/numerov.rs`
  — possible: nothing guards `f = 1 + dr² W / 12 ≤ 0` (`dr² |W| ≥ 12` in a closed channel),
  where `U = 12 / f - 10` diverges or changes sign; `LocalWavelength` clamps the step to
  `dr_min`, which can be too large deep in a repulsive wall (`|W| ~ 1e6` with `dr_min = 1e-2`).
  The log-derivative propagators treat closed references exactly (`tanh`). (found: a64f731)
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
  ("Error handling policy") and awaits the author's decision. Once decided, apply crate by crate;
  `unit_systems` is done (`UnitError` + `try_*` methods). (found: b4dcc23)
- [ ] **unit_systems** `src/atomic_units.rs:133` — make it a standalone crate: move the
  `JsonSchema` impl for `Scalar` out of `atomic_units` (no dependency on the global converter;
  `schemars` feature independent of `au`). (found: b4dcc23)
- [ ] **atomic_systems, cc_calculations** — unit conversion of input still goes through the
  panicking `UnitsConverter::scalar_value` (~50 call sites), so a typo in a compound unit
  (`Inv<Length>`, `Power<…>`, which the schema does not restrict) aborts the whole run. Switch
  to `try_scalar_value` with `anyhow` context, ideally once at input validation. (found: 4cdbcd1)

- [ ] **cc_math_utils** `src/lib.rs:8` — `interpolations` is gated behind feature `faer` but does not
  use `faer`, and no crate enables that feature, so the module is never compiled or tested
  (its tests only run with `--features faer`). (found: b4dcc23)
- [ ] **cc_math_utils** `src/airy.rs` (`test_airy`) — reference literals trigger clippy
  `excessive_precision`. (found: a2351d8)
- [ ] **unit_systems** `src/atomic_units.rs:119` — possible: `UNITS_CONVERTER` is wrapped in
  `RwLock` but nothing in the workspace writes to it; if runtime switching of the target system
  is not planned, a plain `LazyLock<UnitsConverter>` avoids lock handling. (found: b4dcc23)
- [ ] **cc_matrix_utils** `src/faer.rs` — failed LDLᵀ factorisations and EVDs panic (with the
  faer error and the matrix in the message). Under the proposed policy these are numerical
  outcomes and would return `Result`; changing that breaks the API. (found: 3eb8131)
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
- [ ] **hilbert_space** `src/space.rs:82-92` — `SubspaceBasisOf::new` assigns `BasisId::new(0)`,
  and `forget` is public. Calling `forget` before `push_subspace` yields a valid-looking id `0` that
  points to whatever subspace was pushed first. Consider making `forget` private or the id
  `Option`. (found: 3eb8131)
- [ ] **hilbert_space** — unused public items: `into_variant`, `cast_variants!`,
  `Operator::transform`/`transform_rev`, `operator_transform_mel!` (tests only), `indices_iter`.
  Removing them is an API change. (found: 3eb8131)
- [ ] **spin_algebra** `src/angular.rs:38-45` — `From<Spin> for Angular` panics on half-integer
  values, against the API guideline that `From` cannot fail; `TryFrom` would fit (API change).
  (found: ee612f8)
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
- [ ] **cc_propagator** `src/multi_channel/numerov.rs:36,119,281` — stale comments: "look whether
  V(r) is evaluated at correct values" (checked: `f` is at `r`, `r - dr`, `r - 2 dr`, `W` at the
  new point before `perform_step`, the midpoint at `r - dr/2` when halving), "small error here"
  on `halve_the_step` (see the asymmetry entry), and "prev_sol is (1 - T_n)^-1" where `buffer3`
  is `f^-1`. `multi_channel/airy.rs:368` stores the previous `w_ref` in `y1` as scratch space.
  (found: a64f731)
- [ ] **coupled_chan** `src/s_matrix.rs:58-156,158-260` — `from_log_deriv` and `from_ratio`
  duplicate the open/closed classification, momenta, reduction of `K` to the open–open block,
  `S` construction and entrance lookup; only the matching functions differ. (found: ee97779)
- [ ] **coupled_chan** `src/lib.rs:14-22` — `transform`/`transform_rev` duplicate
  `hilbert_space::Operator::transform`/`transform_rev`. (found: ee97779)
- [ ] **atomic_systems** `src/interactions.rs:112,216` — style (API-breaking):
  `LenardJones` (struct and `Interactions` variant) misspells Lennard-Jones; renaming may change
  its serialized name. (found: 83f6165)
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

## Test coverage

- [ ] **single_chan** `src/interaction/morse_long_range.rs:118-139` — the unit tests pin the MLR
  shape only at `r_e`, at `r_ref` (`β = betas[0]`, undamped) and at large `r`; the higher
  `betas` terms and the damped `u_LR` away from large `r` need a literature MLR potential with
  tabulated values (integration test).
  (found: 83f6165)
- [ ] **cc_propagator** `src/multi_channel/{quasiadiabatic_log_derivative,airy}.rs` — every
  multi-channel test couples the channels by a constant rotation, so the eigenvector overlap
  between steps (the core of both methods) is always the identity. Independent reference:
  `W = U(ω r) D U(ω r)ᵀ` with constant `D`, `ω`; in the rotating frame
  `Φ'' + 2ω J Φ' + (D − ω²) Φ = 0` has constant coefficients (4×4 matrix exponential).
  (found: 1ae06b8)
