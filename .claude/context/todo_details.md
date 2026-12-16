# Todo details

Full descriptions of the issues indexed in `todo_list.md`, one line per issue. Don't read this
file whole: look up one issue by its line prefix, e.g. Grep `^- PROP-4:` (or `grep -n '^- PROP-4:'
todo_details.md`).

Line format: `- <ID>: **<crate>** `<file>` (`<symbol>`) — <issue>. <failing case / why it matters>.
(found: <commit>)`. Anchors are file + item name (function, method, type, impl), not line numbers.

- CALC-1: **cc_calculations** `src/calculations/modifications.rs` (`scalar_from_f64_inplace`) — `if value == 0.0 { Scalar::new(0.0, Q::default(), ""); }` builds a scalar and discards it (no assignment, no return), so it does nothing. A scalar whose unit is `""` (allowed for zero inputs, e.g. `energy: [0.0, ""]`) then panics on the unit lookup once a nonzero value is set. Probably meant `*out = …; return;`, but that still leaves `""` units for nonzero values. (found: 4cdbcd1)

- MATU-1: **cc_matrix_utils** `src/faer.rs` (`inverse_ldlt_inplace_nodes`, `inverse_ldlt_inplace`) — possible numerical issue: the propagators invert symmetric *indefinite* matrices (open and closed channels) with unpivoted LDLᵀ. Without pivoting, LDLᵀ is not backward-stable for indefinite matrices, and a (near-)zero pivot panics. Pivoted LBLᵀ exists but is unused because it was not faster. To confirm: compare LDLᵀ and LBLᵀ inverse residuals near channel thresholds / avoided crossings. (found: 3eb8131)

- QOL-1: **cc_qol_utils** `src/hash_vec.rs` (`HashVec::extend_sep`) — sets `index_start = values.len()` instead of `self.vec.len()`. On an empty `HashVec`, `extend_sep(["a","b"], [1, 2])` maps `a→2, b→3` while `vec.len() == 2`, so indexing panics. Duplicate keys also leave stale values in `vec`. Currently unused. (found: 3eb8131)

- QOL-2: **cc_qol_utils** `src/hash_vec.rs` (`HashVec::from_hashmap`) — possible: takes its order from `HashMap` iteration, which is randomised per process. `cc_system` sums operator terms over `.vec` (`cc_system/src/lib.rs`, `System::angular_blocks`), so results may differ in the last bits between runs. To confirm: run the same input twice and compare outputs bitwise. A sorted or `BTreeMap`/`IndexMap` source would make it deterministic. (found: 3eb8131)

- QOL-3: **cc_qol_utils** `src/saving.rs` (`DataSaver::new` writer thread, `DataSaver::send`) — if the writer thread fails (I/O error), it drops the receiver. The next `send` then panics with an opaque `SendError`, and the real I/O error is only printed by `Drop` during unwinding. Under the proposed policy (WS-1), `send` should return a `Result` that carries the thread's error. (found: 3eb8131)

- PROP-1: **cc_propagator** `src/single_channel/imbedding.rs` (`airy_power_series`, `airy_deriv_power_series`, `airy_power_series_odd`, `airy_deriv_power_series_odd`, `airy_power_series_even`, `airy_deriv_power_series_even`) — the "possibly inaccurate" warnings check `series.len() == n_max`, but these series can hold `n_max + 1` terms, so the warning does not fire when the series is exhausted (only `power_expansion_at_one` is right). (found: 4eeed5f)

- CC-1: **coupled_chan** `src/coupling.rs` (`CollisionWMatrix::new`, `size`, `id`), `src/coupling/composite.rs` (`Composite::value_inplace`) — possible: `CollisionWMatrix::new` accepts a coupling of size 0 ("no coupling"), but `size()` and `id` use the coupling's size, so the `W` matrix is 0×0 instead of the asymptote's size. `cc_system::System::coupling` returns an empty `Composite` when every potential mask is zero. In addition, `Composite::value_inplace` with no components does not zero the target matrix, unlike the trait default. (found: ee97779)

- PROP-2: **cc_propagator** `src/multi_channel/airy.rs`, `diabatic_log_derivative.rs`, `quasiadiabatic_log_derivative.rs` (`perform_step`) — numerical: each step loses ~`1e-15 / h` relative precision, since `y1`, `y4`, `y23 ~ 1/h` cancel in `y4 - y23 (Y + y1)^-1 y23`. This sets an accuracy floor: power laws with Airy give a worst error of 1.2e-6 at `dr_min = 1e-5` (1.7e-8 at 1e-3, tolerance 1e-7), and a tighter tolerance is worse (9e-8 at 1e-9). Fixed for the single channel by `single_channel/imbedding.rs` (`ReducedImbeddings`: imbeddings less `1/h`, from a series for `|W| h² < 1`), which gives 5e-11 and 6e-13 there for `dr_min = 1e-5`. Same form for matrices, with `a`, `b`, `d` the reduced `y1`, `y23`, `y4`: `Y_new = d - 2b - h b² + (1 + h b) S (1 + h b)`, `S = M^-1 (Y + a)`, `M = 1 + h (Y + a) = h (Y + y1)` (same inertia up to the sign of `h`); costs one extra matrix product for Airy (diagonal `a`, `b`, `d`). The two-half-step methods need also `c = 4h/3 W̃(c)` as `-(4h/3) (1 + X)^-1 (W_c - W_ref)`, `X = h²/6 (W_c - W_ref)`, instead of `8/h ((1 + X)^-1 - 1)`, and the elimination of the midpoint with `1/h` removed: about three extra products. Suggested order: Airy, then the other two. (found: 1ae06b8)

- PROP-3: **cc_propagator** `src/single_channel/log_derivative.rs` (`LogDerivative::step_r_target`), `src/multi_channel/diabatic_log_derivative.rs` and `quasiadiabatic_log_derivative.rs` (`perform_step`) — possible, low priority: the constant-reference node count adds at most one node per channel and step, so it is wrong for steps longer than `λ/2` (`wave_ratio < 2`), which are too coarse for these methods anyway. The exact count of a step made of two half-sectors `h` adds, for outward steps, the negative eigenvalues of the eliminated midpoint `z^-1 = 2 y14 + ...` (`dim - negative` inwards) and `2 floor(k |h| / π)` per channel. Caution for `Johnson`: the correction term in `z^-1` changes sign in a strongly closed channel with a coarse step (`h² |W| > 6`), which would count spurious nodes in the repulsive wall. (found: a64f731)

- PROP-4: **cc_propagator** `src/multi_channel/numerov.rs` (`RatioNumerov::halve_the_step`, `perform_step`) — possible: the ratio `R = F(r) F(r - dr)^-1` is inverted with `inverse_ldlt_inplace`, which reads only the lower triangle. `R` is symmetric for the discrete Numerov sequence (conserved discrete Wronskian), but the Taylor start (`partial_piv_lu` in `new`) and the halving/doubling rescalings (`f' f^-1 R f_last f_last'^-1`, `U'^-1 (R + I)`) are symmetric only up to truncation, and the next inversion silently drops the asymmetry. Measured for `W = U(r/2) diag(1 + 40 e^-r, 0.5 - 0.3 e^-r) U(r/2)ᵀ`: relative asymmetry `~ dr^5` after doubling (1.8e-8 at `dr = 0.026`) and 1e-7 after halving at `dr = 0.013–0.026`, above the local Numerov error `~ dr^6`. The tests do not see it: with a constant rotation `W` and `Y` commute. To confirm the effect on the solution: compare with a reference for `r`-dependent coupling (PROP-15); possible fixes: symmetrise `(R + Rᵀ) / 2` after rescaling, or a general (LU) inverse there. Also, for an indefinite `R` (a node of one coupled channel near mid-step) the unpivoted LDLᵀ has pivots `~ dr` (MATU-1). (found: a64f731)

- PROP-5: **cc_propagator** `src/multi_channel/diabatic_log_derivative.rs` (`imbedding14` and the other imbeddings of `DiabaticManolopoulos`), `src/multi_channel/quasiadiabatic_log_derivative.rs` (`perform_step` imbeddings), `src/multi_channel/airy.rs` — a reference value `W = 0` exactly (zero energy where the potential is exactly zero, e.g. truncated or beyond an interpolation table) gives `k / tan(k h) = 0 / 0 = NaN`. The `k → 0` limits are `1/h` (`y14`, `y23`). Fixed for the single channel by the series of `single_channel/imbedding.rs` (test `test_zero_w`); using it for the multi-channel steps (PROP-2) fixes it there too. The Airy propagator does not produce NaN, but `get_imbeddings` (`single_channel/imbedding.rs`) replaces `W' = 0` by `1e-30`, which for `W = 0` gives `x ~ 1e-10 dr` in the non-asymptotic branch and phase differences over `dx ~ 1e-10 dr`: relative error 1.7e-7 / 5.8e-6 / 4.0e-5 for `ψ = 1 + r/2` over `[1, 11]` with `dr = 1 / 0.1 / 0.01` (1e-11 for `W = 1e-12`). (found: a64f731)

- PROP-6: **cc_propagator** `src/single_channel/imbedding.rs` (`get_imbeddings`, `ASYMPTOTIC_CRITERION` branch) — takes the asymptotic branch when `|x| ≥ 20` at the start of the step only, but `airy_x`/`airy_y` expand in `dx / x` and assume `|dx / x| ≪ 1`. One step of `W = -r` (exact for any step): `x = -21 → -10`: error O(1); `-25 → -12`: 3–5; `-30 → -15`: 1e-4; `-40 → -20`: 3e-4; `21 → 2`, `25 → 5`, `-21 → 0 / 5`: inf/NaN; the series print "possibly inaccurate" warnings. Reachable: for near-linear `W` the error estimate lets `ErrorEstimated` grow the step to `dr_max`, and `dx = α dr` with `α = |W'|^(1/3)` is large where `W'` is. Needs `|x + dx| ≥ 20` with the same sign and a bound on `|dx / x|` (otherwise the `eval_airy` branches); shared by the multi-channel Airy propagator. (found: a64f731)

- PROP-7: **cc_propagator** `src/multi_channel.rs` (`local_wavelength`) — possible: the step size of the diabatic propagators and the multi-channel Numerov comes from the largest *diagonal* element of `W`, ignoring the coupling: for `W = [[0, c], [c, 0]]` it gives `λ = ∞` (step `dr_max`) although the eigenvalues are `±c`. A cheap bound (e.g. the largest Gershgorin radius `max_i Σ_j |W_ij|`) would cover it. `partial_cmp(...).unwrap()` panics without context on a NaN in `W` (also `QuasiAdiabaticLogDerivative::step_r_target`). (found: a64f731)

- PROP-8: **cc_propagator** `src/multi_channel/airy.rs` (`AiryLogDerivativeStep::get_w_ref_local`, `average_wave_vector`), `src/step_strategy.rs` (`LinearRefStepStrat::get_step`) — possible: the multi-channel Airy error estimate averages `|W''|` over all channels (and normalises by the average wave vector), so one channel with large `W''` among `n` is diluted by `1/n` and gets too long steps; the off-diagonal `W'` term uses the maximum. Also the tolerance is relative to `k`, so near a threshold (`k → 0`, e.g. zero-energy scattering length) `factor = (tolerance k / error)^(1/3) → 0` and steps fall to `dr_min` with the round-off cost of PROP-2. (found: a64f731)

- PROP-9: **cc_propagator** `src/single_channel/numerov.rs` (`numerov_f`, `RatioNumerov::halve_the_step`, `perform_step`), `src/multi_channel/numerov.rs` (`set_numerov_f`, same methods) — possible: nothing guards `f = 1 + dr² W / 12 ≤ 0` (`dr² |W| ≥ 12` in a closed channel), where `U = 12 / f - 10` diverges or changes sign; `LocalWavelength` clamps the step to `dr_min`, which can be too large deep in a repulsive wall (`|W| ~ 1e6` with `dr_min = 1e-2`). The log-derivative propagators treat closed references exactly (`tanh`). (found: a64f731)

- CC-2: **coupled_chan** `src/coupling/composite.rs`, `src/coupling/diagonal.rs` (`RCoupling::asymptote_dep` impls for `Composite`, `Diagonal`) — `todo!()`; nothing calls it outside the crate today, but any caller panics. (found: ee97779)

- ATOM-1: **atomic_systems** `src/lib.rs` (`HalfI32Scheme`) — the schema of signed projections has `range(min = 0)`, so the JSON schema rejects negative `projection` values (`rotor_atom_basis.rs` `TRAMRotorAtomBasisRecipe`, `cc_problems` `problems/diatom_in_b_field.rs`). (found: ee97779)

- ATOM-2: **atomic_systems** `src/operator_mel.rs` (`dipole_dipole_tram_mel`) — uses `wigner_3j(n_tot.bra.s, 2, n_tot.bra.s, …)` for the Wigner–Eckart factor of `N_tot`, which must be `(N' 2 N; −M' q M)`. Elements with `N' ≠ N` (the dipolar term couples `l` to `l ± 2` and so changes `N`) are wrong; `aniso_hifi_tram_mel` has the correct `ket.s`. The function is currently unused. (found: ee97779)

- CALC-2: **cc_calculations** `src/calculations/bound_states.rs` (`bound_mismatch`, `bound_wave`) — build the inward boundary from `input.boundaries.0`; `boundaries.1` is never used. Same in `cc_problems` `problems/single_chan.rs` (`bound_mismatch`, `bound_wave`). (found: ee97779)

- CALC-3: **cc_calculations** `src/calculations/bound_states.rs` (`bisection_search`) — looks for the upper bracket with `.skip(node_index + 1)` (`brent_search` uses `.skip(node_index)`, and `upper_bounds[k]` brackets state `k`). For the last state in range the iterator is empty and `.unwrap()` panics; for others a looser bracket is used. Same in `cc_problems` `problems/single_chan.rs` (`bisection_search`). (found: ee97779)

- CALC-4: **cc_calculations** `src/calculations/dependence.rs` (`DependenceCalc::run`, `prep.sort_by`) — the comparator is not a total order (`(CalcChange, CalcChange)` → `Greater`, `(BasisChange, BasisChange)` → `Less`). Since Rust 1.81 `sort_by` may panic on such comparators; a key-based `sort_by_key` on the variant rank would be stable and valid. (found: ee97779)

- CALC-5: **cc_calculations** `src/calculations/dependence.rs` (`num_linspace`) — the integer version truncates the step (`0..=10`, `n = 4` gives `0, 3, 6, 9`, never `end`), and when `|step| < 1` it counts upwards from `start` even for decreasing ranges. (found: ee97779)

- CALC-6: **cc_calculations** `src/calculations/scattering.rs` (`Boundary::get_boundary`, `VanishingWkb` arm) — possible: sets the derivative to `±√max(W, 0)`. Scattering asserts all channels closed (`W < 0`) at `r_min`, so the boundary log-derivative is always `0`; the decaying WKB solution has `±√(−W)`. Same in `cc_problems` `problems/single_chan.rs` (`SingleBoundary::VanishingWkb`). Effect may be small because closed channels forget the initial log-derivative. (found: ee97779)

- CALC-7: **cc_calculations** `src/potential_scalings.rs` (`PecPolarizationScalingMod::prep_modify`) — possible: setting a PEC scaling inserts a fresh `PecScaling::new(value, type)`, resetting the other scaling types of that configuration to 1 (e.g. a `short_range` grid over a configuration with a fixed `long_range` scaling loses the latter). The following lines then re-apply the same value. (found: ee97779)

- CALC-8: **cc_calculations** `src/calculations/resonances.rs` (`ResonancesCalc::calculate`) — possible: the dependant modifier is applied to `bound_input` only; if it is a calc-input change (e.g. `energy`), the scattering evaluations do not see it. Works only for dependants that change the `System`. (found: ee97779)

- PRB-2: **cc_problems** `src/problems/rotor_atom_in_b_field.rs` (`build`, `params.pes.0[&SpinConfiguration::Spin(p.s())]`) — the PES of every spin configuration reachable from the basis spins is looked up by map indexing, so an input that lacks one panics with a bare "key not found" instead of an error naming the missing configuration. Input comes from the user's JSON, so under WS-1 this should be checked at validation. (found: f7e42f2)

- WS-1: **workspace** — error handling is inconsistent; a policy is proposed in `workspace.md` ("Error handling policy") and awaits the author's decision. Once decided, apply crate by crate; `unit_systems` is done (`UnitError` + `try_*` methods). (found: b4dcc23)

- UNIT-1: **unit_systems** `src/atomic_units.rs` (`impl JsonSchema for Scalar<Q>`) — make it a standalone crate: move the `JsonSchema` impl for `Scalar` out of `atomic_units` (no dependency on the global converter; `schemars` feature independent of `au`). (found: b4dcc23)

- WS-2: **atomic_systems, cc_calculations** — unit conversion of input still goes through the panicking `UnitsConverter::scalar_value` (~50 call sites), so a typo in a compound unit (`Inv<Length>`, `Power<…>`, which the schema does not restrict) aborts the whole run. Switch to `try_scalar_value` with `anyhow` context, ideally once at input validation. (found: 4cdbcd1)

- MATH-1: **cc_math_utils** `src/lib.rs` (`mod interpolations`) — gated behind feature `faer` but does not use `faer`, and no crate enables that feature, so the module is never compiled or tested (its tests only run with `--features faer`). (found: b4dcc23)

- MATH-2: **cc_math_utils** `src/airy.rs` (`test_airy`) — reference literals trigger clippy `excessive_precision`. (found: a2351d8)

- UNIT-2: **unit_systems** `src/atomic_units.rs` (`UNITS_CONVERTER`) — possible: wrapped in `RwLock` but nothing in the workspace writes to it; if runtime switching of the target system is not planned, a plain `LazyLock<UnitsConverter>` avoids lock handling. (found: b4dcc23)

- MATU-2: **cc_matrix_utils** `src/faer.rs` — failed LDLᵀ factorisations and EVDs panic (with the faer error and the matrix in the message). Under the proposed policy (WS-1) these are numerical outcomes and would return `Result`; changing that breaks the API. (found: 3eb8131)

- MATU-3: **cc_matrix_utils** — `nalgebra`/`ndarray` modules are never enabled by any crate and there are no tests, so they are only compiled with `--all-features`. Consider a CI/`cargo hack` check until the backend-trait design is settled. (found: 3eb8131)

- QOL-4: **cc_qol_utils** — legacy, unused public items: `problem_selector` module (`get_args`, `ProblemSelector`, `problems_impl!`), `make_cache!`/`cache_function!`, `params::Params`, `PotentialLoader`, `saving::DatFormat`, `HashVec::extend_sep`. Candidates for removal, at the author's discretion. (found: 3eb8131)

- WS-3: **cc_problems, coupled_chan_cli** `Cargo.toml` — `cc_qol_utils` is a declared dependency but is not used in either crate. (found: 3eb8131)

- QOL-5: **cc_qol_utils** `src/hash_vec.rs` (`HashVec` fields `map`, `vec`) — `pub`, so callers can break the index invariant; `cc_system` relies on `.vec` directly. Consider accessor methods (`values()`, `values_mut()`, `iter()`). (found: 3eb8131)

- QOL-6: **cc_qol_utils** `src/hash_vec.rs` (`impl HashVec`, `extend_sep`) — the `impl` block bounds `Key: Clone + Debug`, which only `mapped` (Clone) needs; `insert`/`extend` don't. `extend_sep` calls `.into_iter()` on an iterator a second time. (found: 3eb8131)

- QOL-7: **cc_qol_utils** `src/saving.rs` (`DataSaver::new`, `Drop for DataSaver`) — `path.to_str().unwrap()` panics on non-UTF-8 paths (use `path.display()`). `if let Some(tx) = self.tx.take() { drop(tx) }` could be `self.tx.take();`. The `exists()` check before `create_dir_all` is redundant. (found: 3eb8131)

- QOL-8: **cc_qol_utils** `src/saving.rs` (`DatFormat` impls, `format_data`) — the three impls repeat the same comma-joining loop; a shared helper over an iterator would cover all three. (found: 3eb8131)

- HS-1: **hilbert_space** `src/space.rs` (`SubspaceBasisOf::new`, `forget`) — `new` assigns `BasisId::new(0)`, and `forget` is public. Calling `forget` before `push_subspace` yields a valid-looking id `0` that points to whatever subspace was pushed first. Consider making `forget` private or the id `Option`. (found: 3eb8131)

- HS-2: **hilbert_space** — unused public items: `into_variant`, `cast_variants!`, `Operator::transform`/`transform_rev`, `operator_transform_mel!` (tests only), `indices_iter`. Removing them is an API change. (found: 3eb8131)

- SPIN-1: **spin_algebra** `src/angular.rs` (`impl From<Spin> for Angular`) — panics on half-integer values, against the API guideline that `From` cannot fail; `TryFrom` would fit (API change). (found: ee612f8)

- PROP-10: **cc_propagator** — duplication: the `Direction` → signed `dr` match is in all 7 constructors (could be a `Boundary` method); `step`/`propagate_to` repeat the back-transform to the diabatic basis in `QuasiAdiabaticLogDerivative` and multi-channel `AiryLogDerivative` (`impl Propagator`); `new`/`from_log_derivative` repeat setup; `QuasiAdiabaticLogDerivative::step_r_target` reimplements `local_wavelength`. (found: 4eeed5f)

- PROP-11: **cc_propagator** `src/single_channel/imbedding.rs` (`power_expansion_at_one` and the `airy_*power_series*` helpers) — the series helpers allocate a `Vec` per call (several per step, in every channel for the multi-channel Airy) and warn with `println!` from a library. The four odd/even series are near-copies. (found: 4eeed5f)

- PROP-12: **cc_propagator** `src/single_channel/airy.rs`, `src/multi_channel/airy.rs` (`SQRT_3`, `FRAC_1_SQRT_3`, `use std::f64;`) — the constants are defined in both files (the multi-channel one already imports `get_imbeddings` from the single-channel module, so it could import these too), and `use std::f64;` is redundant (the primitive's methods resolve without it). (found: 4eeed5f)

- PROP-13: **cc_propagator** — unused/over-exposed items: `PropagatorWatcher` (unused), `AiryLogDerivativeStep` is `pub` but internal. The diagonal helpers shared by three propagators live in `diabatic_log_derivative.rs`; `multi_channel.rs` would fit better. `average_wave_length` in `multi_channel/airy.rs` (`AiryLogDerivativeStep::get_init_prev_w_ref`) holds a wave vector. (found: 4eeed5f)

- PROP-14: **cc_propagator** `src/multi_channel/numerov.rs` (module comment above `RatioNumerov`), `src/multi_channel/airy.rs` (`AiryLogDerivativeStep::get_w_ref_local`) — stale comment: "look whether V(r) is evaluated at correct values" (checked: `f` and `W` are at `r`, `r - dr`, `r - 2 dr`, the midpoint at `r - dr/2` when halving). `get_w_ref_local` stores the previous `w_ref` in `y1` as scratch space. (found: a64f731)

- CC-3: **coupled_chan** `src/s_matrix.rs` (`SMatrix::from_log_deriv`, `SMatrix::from_ratio`) — duplicate the open/closed classification, momenta, reduction of `K` to the open–open block, `S` construction and entrance lookup; only the matching functions differ. (found: ee97779)

- CC-4: **coupled_chan** `src/lib.rs` (`transform`, `transform_rev`) — duplicate `hilbert_space::Operator::transform`/`transform_rev`. (found: ee97779)

- ATOM-3: **atomic_systems** `src/interactions.rs` (`LenardJones` struct, `Interactions::LenardJones` variant) — style (API-breaking): misspells Lennard-Jones; renaming may change its serialized name. (found: 83f6165)

- DRV-1: **cc_derive** `src/lib.rs` (`cc_problems_path`, `is_nested`) — `cc_problems_path` resolves `cc_system`, not `cc_problems`; `is_nested` discards `parse_nested_meta` errors, so a typo like `#[parameter(nestd)]` is silently treated as a plain field; a missing `cc_system` dependency panics instead of emitting `compile_error!`. (found: ee97779)

- ATOM-4: **atomic_systems** `src/interactions.rs` (`Interactions::scaled_interactions`, `Spline` arm) — the scaling asserts have swapped messages (the `long_range` check says "short range" and vice versa). (found: ee97779)

- ATOM-5: **atomic_systems** — style: `operator_mel.rs` closed-form TRAM elements (`percival_coef*`, `*_tram_mel`, `singlet/triplet_projection_uncoupled`) are unused, and `percival_coef` / `percival_coef_tram_mel` duplicate each other; `diatom_operators.rs` repeats the Zeeman/hifi closures per basis with only subsystem selectors changing; `CoupledDiatomBasis::new` (`diatom_basis.rs`) warns with `println!` from a library; `Analytic` (`interactions.rs`) derives `Parameters` without needing it; `SpinRotationSpec` builds the spin–spin dipolar + second-order SO curve, so the name does not match. (found: ee97779)

- CALC-9: **cc_calculations** — style: the "rebuild `System` after basis change" code appears in `ModifyParam::modify` and twice in `DependenceCalc::run` (`dependence.rs`); `ParallelExecutor::par_execute` prints per-item errors and always returns `Ok`; `DependenceCalc::run` prints the basis with `println!`; `brent_search`/`bisection_search` share the bracket-update block (`bound_states.rs`); `GridParams::validate_grid` repeats the key lookup per variant (`if let None = …find` instead of `contains_key`); `PesPolarizationScalingMod::prep_modify` repeats the update block for the single and all-configuration cases. (The no-op `Scalar` in `scalar_from_f64_inplace` is CALC-1.) (found: ee97779)

- PRB-1: **cc_problems** — duplication: `problems/single_chan.rs` re-implements the bound-state search (`BoundStateCalc`, `brent_search`, `bisection_search`, `bound_mismatch`, `bound_wave`, `WaveFunction`) and the boundary/propagator enums of `cc_calculations` for the single-channel `WFunction`; `*_params_search_mods` are identical to `*_params_mods` in both `problems/diatom_in_b_field.rs` and `problems/rotor_atom_in_b_field.rs`; the two B-field problems repeat the same six calc constructors. (found: ee97779)

- CLI-1: **coupled_chan_cli** — style: `parse_input` (`src/problem.rs`) panics (`unwrap`/`panic!`) although callers return `anyhow::Result`; `merge` duplicates `merge_inplace`; `ProgramInput` mirrors `ProblemInput` without the worker fields; the `--plugin` argument is unused; `SchemeArgs` field docs both say "input file path" (`src/scheme.rs`); `clebsch-gordan` and `coupled_chan` are declared dependencies but unused. (found: ee97779)

- SCH-1: **single_chan** `src/interaction/morse_long_range.rs` (`mod tests`) — the unit tests pin the MLR shape only at `r_e`, at `r_ref` (`β = betas[0]`, undamped) and at large `r`; the higher `betas` terms and the damped `u_LR` away from large `r` need a literature MLR potential with tabulated values (integration test). (found: 83f6165)

- PROP-15: **cc_propagator** `src/multi_channel/quasiadiabatic_log_derivative.rs`, `src/multi_channel/airy.rs` (`multi_channel::tests`) — every multi-channel test couples the channels by a constant rotation, so the eigenvector overlap between steps (the core of both methods) is always the identity. Independent reference: `W = U(ω r) D U(ω r)ᵀ` with constant `D`, `ω`; in the rotating frame `Φ'' + 2ω J Φ' + (D − ω²) Φ = 0` has constant coefficients (4×4 matrix exponential). (found: 1ae06b8)
