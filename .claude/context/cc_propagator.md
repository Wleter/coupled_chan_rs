<!-- synced: 66aaecd -->
# cc_propagator

Radial propagators for the single- and multi-channel Schrödinger equation. Each propagator holds
a borrowed `W` (`WFunction` or `WMatrix`), a step strategy and its own scratch buffers, and steps
the solution (`Ratio` for Numerov, `LogDeriv` for the log-derivative methods) with `step` or
`propagate_to`. Log-derivative propagators also count nodes and can report step-to-step
connection matrices to a watcher (for wavefunction reconstruction).

**Depends on (internal):** `cc_math_utils` (Airy functions), `cc_matrix_utils[faer]` (only with
`multi_channel`) · **Used by:** `single_chan` (`single_channel`), `coupled_chan`
(`multi_channel`), `cc_calculations` (through `coupled_chan` re-exports), `benches`

Features: `single_channel` (default), `multi_channel` (faer; enables `single_channel`, since
`multi_channel::airy` uses `single_channel::imbedding`).

## Files

### `src/lib.rs`
Core types and traits shared by all propagators.
- `Repr` (marker trait), `Ratio<T>`, `LogDeriv<T>` — representation of the propagated solution.
- `Direction` (`Inwards`/`Outwards`; `signed_step(step)` (`pub(crate)`) gives the initial `dr`
  in every constructor), `Boundary<T>` — start radius, direction, value, derivative.
- `BoundaryCondition` — `VanishingWkb` (default) / `Set { value, derivative }`: how a propagation
  starts, independent of `W`; shared by bound-state and scattering calculations. Converted by
  `single_channel_boundary` (in `single_channel.rs`) and `multi_channel_boundary` (in
  `multi_channel.rs`).
- `Solution<R>` — current `r`, signed step `dr`, solution `sol`.
- `Propagator<R>` (trait) — `step`, `propagate_to(r)`.
- `step_towards(r, r_target, dr)` (`pub(crate)`) — length and end radius of a step, landing
  exactly on the target if there is one; used by all log-derivative propagators.
- `Nodes(u64)`, `WithNodeCount` — accumulated node count.
- `ConnectionWatcher<T>`, `WithConnectionWatcher<'a, T>` — per-step callback receiving the end
  radius `r_n` and the connection `C_n`.
- `WaveStorage<T>` — `ConnectionWatcher` storing radii and connections.
- `test_utils` (`cfg(test)`) — `AnalyticChannel`s, error scales, `zeros`, 45° rotation,
  NaN-propagating `max_error`; step grids, start sweep and row printing of the accuracy tables;
  shared by the single- and multi-channel tests.

### `src/step_strategy.rs`
Step-size rules; returned steps carry the sign of `dr_prev`.
- `ConstRefStepStrat` — `Fixed`, `LocalWavelength`, `Transitioned`.
- `LinearRefStepStrat` — `Fixed`, `ErrorEstimated` (`tolerance` per radian of phase;
  `get_step(r, dr_prev, allowed_step)` takes a closure `tolerance -> largest step`;
  `damp_towards_origin` shrinks steps towards `r = 0` by `(|r + dr| / |r|)^3`),
  `Transitioned`.
- `AiryStepErrors` — phase errors per radian of an Airy step, kept per term for monitoring:
  `curvature` (`5 avg|W''| h³ / (576 avg k)`, a bound that also covers the odd `W'''` residual;
  the old code had `1/12`, i.e. old tolerance `t` ≈ new `t / 9.6`) and `coupling` (largest
  `|W'_ij| max(q_i, q_j) h² / (12 q_i q_j)`); `largest_step(tolerance)`. Derivation in its
  rustdoc. Test strategies use tolerance `1e-8` (= old `1e-7`).
- `tests` — `Transitioned` selection for both strategies, both directions; the damping towards
  the origin on both sides of it; `AiryStepErrors` values and `largest_step`. The other tests
  run without the damping.

### `src/single_channel.rs` (feature `single_channel`)
- `WFunction` (trait) — `value(r)` of `W`.
- `SingleChanLogDerivMethod` (trait) — a method with its step strategy: `propagator<'a, W>(boundary,
  &'a W) -> Box<dyn SingleChanLogDerivPropagator<'a>>`; used by `single_chan::bound::BoundSetup`.
  Each propagator file has a `…Method` struct implementing it (or `LogDerivMethod`).
- `BoundaryCondition::single_channel_boundary(r, direction, w) -> Boundary<f64>` — `VanishingWkb`
  gives value 1, derivative `±sqrt(max(-W, 0))` growing in the propagation direction.
- `local_wavelength(w)` (`pub(crate)`) — `2π / sqrt(|W|)`; shared with the multi-channel steps.
- `SingleChanLogDerivPropagator<'a>` — blanket trait alias for `Propagator<LogDeriv<f64>> +
  WithNodeCount + WithConnectionWatcher`.
- `WaveStorage<f64>::reconstruct(wave_init, last_first)` — wavefunction at the stored radii (the
  start radius is not stored).
- `tests` — Numerov, log-derivative, Airy vs analytic channels (linear, free waves, power laws),
  both directions; node counts; reconstruction; Numerov step doubling; Airy imbedding branches;
  `single_channel_boundary` branches.
  `accuracy_table` (ignored) prints typical/worst errors per step setting; run with
  `.claude/scripts/accuracy.sh`.

### `src/single_channel/numerov.rs`
- `RatioNumerov` — renormalised Numerov (doi:10.1063/1.435384) with step halving/doubling; no
  node count.
- `w_derivatives`, `taylor_solution` (`pub(crate)`, generic over `f64`/`Matrix`) — Taylor start
  values from the boundary; shared with the multi-channel Numerov.

### `src/single_channel/imbedding.rs` (`pub(crate)`)
- `ReducedImbeddings` — `y1`, `y23`, `y4` less `1/dr`; `constant(w, dr)`, `linear(w, w', dr)`
  (series for `|W| dr² < 1`, otherwise closed forms / `get_imbeddings`), `step(y, dr)` without the
  `1/dr` cancellation, returning an `ImbeddingStep`; `factor_and_shift(dr)` — its diagonal parts,
  also for a matrix `y`. Used by all log-derivative propagators.
- `get_imbeddings(w_ref, w_deriv_ref, dr)` (private) — full Airy imbeddings `y1`, `y23`, `y4`
  (doi:10.1063/1.4891809), with the asymptotic expansions they use (only for `|x| >= 20` at both
  ends and `|dx| <= 0.25 min |x|`, otherwise `eval_airy`). The series come from one term
  generator (`airy_terms`, `airy_deriv_term`, `alternating_part`) and are summed without
  allocation by `sum_series(terms, acc)` (compensated, accuracy relative to the first term,
  panics if the capped terms run out; within the asymptotic branch ~30 terms suffice, tested at
  its edge).
- `reference_nodes(w_ref, w_deriv_ref, dr, y23)` — zeros of the reference solution within a step,
  for the node count of long steps; shared with the multi-channel Airy propagator.

### `src/single_channel/log_derivative.rs`
- `LogDerivative` — Manolopoulos-style log-derivative, constant reference at the half step;
  counts nodes.
- `LogDerivativeMethod { step: ConstRefStepStrat }` — its `SingleChanLogDerivMethod`.

### `src/single_channel/airy.rs`
- `AiryLogDerivative` — Airy (linear-reference) log-derivative with `LinearRefStepStrat`; counts
  nodes; `step_errors()` of the last step.
- `AiryMethod { step: LinearRefStepStrat }` — its `SingleChanLogDerivMethod`.

### `src/multi_channel.rs` (feature `multi_channel`)
- `Matrix = Mat<f64>` — matrix type of all multi-channel propagators.
- `WMatrix<E>` (trait) — `size`, `value_inplace(r, &mut Mat)`.
- `BoundaryCondition::multi_channel_boundary(r, direction, w) -> Boundary<Matrix>` — `VanishingWkb`
  in the eigenbasis of `W(r)`: unit value, derivative `U diag(±sqrt(max(-w_i, 0))) Uᵀ` (panics if
  the eigendecomposition fails); `Set` times the unit matrix. Tested on a rotated closed/open pair.
- `local_wavelength(w)` (private) — step scale of the diabatic log-derivatives and Numerov: `O(n²)`
  estimate of the largest eigenvalue, diagonal plus the pairwise level repulsion (between the
  largest diagonal element and the Gershgorin bound), at least `|max W_ii|`. `largest(values)` —
  maximum with a NaN panic, also used by the quasi-adiabatic step on the eigenvalues.
- `LogDerivativePropagator<'a>` — blanket trait alias, as in single channel.
- `LogDerivMethod` (trait) — multi-channel counterpart of `SingleChanLogDerivMethod`, returning
  `Box<dyn LogDerivativePropagator<'a>>`; used by `coupled_chan::bound::BoundSetup`.
- Matrix helpers (`pub(crate)`) shared by the log-derivative propagators: `symmetric_matmul`
  (lower triangle, mirrored), `identity_plus_scaled`, `diag_mat_mul_inplace`,
  `mat_diag_mul_inplace`, `mat_diag_add/sub_inplace`, `to_diabatic_basis` (`T^T Y T`, used by
  the quasi-adiabatic and Airy propagators to return the diabatic solution).
- `WaveStorage<Matrix>::reconstruct(wave_init, last_first)` — as in single channel.
- `tests` — all five propagators vs two rotated analytic channels (linear, free/closed, power
  laws), both directions; node counts; reconstruction; Numerov step doubling;
  `from_log_derivative` handover; `accuracy_table` as in single channel; the
  log-derivative methods compared for 30 channels with `r`-dependent coupling.

### `src/multi_channel/numerov.rs`
- `RatioNumerov` — matrix renormalised Numerov (doi:10.1063/1.436421) with halving/doubling; no
  node count; not used outside the crate.

### `src/multi_channel/diabatic_log_derivative.rs`
- `DiabaticLogDerivative<'a, R, W>` — log-derivative in the diabatic basis, reference chosen by
  `R: LogDerivReference` (doi:10.1063/1.451472).
- `LogDerivReference` (trait) — the diagonal reference `w_ref` of a step.
- `LogDerivativeStep` (private) — the two-half-step formulas without `1/dr`, derived in its docs.
- `Johnson` (zero reference) / `DiabaticManolopoulos` (diagonal of `W`); aliases
  `JohnsonLogDerivative`, `ManolopoulosLogDerivative`.
- `new(w, step, boundary)`, `from_log_derivative(w, step, solution, nodes)` — the latter is how
  `cc_calculations` switches propagators mid-run; in all three multi-channel log-derivative
  propagators `new` builds the solution from the boundary and delegates to it.
- `JohnsonMethod`, `ManolopoulosMethod` (`{ step: ConstRefStepStrat }`) — their `LogDerivMethod`s.

### `src/multi_channel/quasiadiabatic_log_derivative.rs`
- `QuasiAdiabaticLogDerivative` — Manolopoulos log-derivative in the local adiabatic basis
  (`solution_local`; `solution` is diabatic). `new`, `from_log_derivative`.
- `QuasiAdiabaticMethod { step: ConstRefStepStrat }` — its `LogDerivMethod`.

### `src/multi_channel/airy.rs`
- `AiryLogDerivative` — Airy log-derivative in the local adiabatic basis of the step-averaged
  `W`. `new`, `from_log_derivative`, `step_errors()` of the last step.
- `AiryMethod { step: LinearRefStepStrat }` — its `LogDerivMethod`.
- `AiryLogDerivativeStep` (private) — keeps the previous `w_ref` in `w_ref_prev` for the `W''`
  estimate; fills `AiryStepErrors` (private `coupling_errors`, `local_wave_number`
  `max(sqrt|W|, |W'|^(1/3))`).

## Conventions and invariants

- Equation: `psi'' + W psi = 0`, `W > 0` in open channels. "Sign change because of different
  convention" comments refer to papers using `psi'' = W psi`.
- `dr` is signed; `Direction::Inwards` gives `dr < 0`.
- `propagate_to(r)`: log-derivative propagators land exactly on `r` (`step_towards` keeps the
  last step at least `|dr| / 2` and sets its end to `r`); Numerov ones may pass it.
- Numerov `Ratio` holds `F(r) F(r - dr)^-1` with `F = (1 + dr² W / 12) psi`, not the ratio of
  `psi`; halving/doubling rebuild `f` from stored `W`, never by rescaling `f`.
- The multi-channel log-derivative must stay exactly symmetric: products that are symmetric only
  analytically are calculated as a lower triangle and mirrored (`symmetric_matmul`). In Airy, with
  the full product the asymmetry grows from rounding to 100% within ~1000 steps of 50 channels;
  two channels do not show it.
- The multi-channel Airy error is `~dr²` with `r`-dependent coupling (the off-diagonal `W'` in the
  local basis is neglected, but enters the step estimate).
- Node counting: negative eigenvalues of `dr (Y + y1) = 1 + dr (Y + a)`, with `a = y1 - 1/dr`, in
  both directions (LDLᵀ inertia via `inverse_ldlt_inplace_nodes`); the Airy propagators add
  `reference_nodes` per channel, so their count holds for any step length. The constant-reference
  ones count at most one node per channel and step (PROP-3).
- Connections: `C_n` maps `psi(r_n)` to `psi(r_{n-1})`, always reported in the diabatic basis.
  After `propagate_to(r_match)` the last stored radius is `r_match`, so
  `reconstruct(wave_at_match, true)` starts at the matching point.
- Multi-channel steps are allocation-free (preallocated matrices, `MemBuffer`s); constructors and
  `WaveStorage` clones allocate.
- Symmetric matrices (log-derivative, `W`) are inverted with unpivoted LDLᵀ (MATU-1, PROP-4).
- Downstream, `cc_calculations` uses the four multi-channel log-derivative propagators; the
  Numerov propagators are only tested here.
