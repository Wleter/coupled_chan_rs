<!-- synced: 4eeed5f -->
# cc_propagator

Radial propagators for the single- and multi-channel Schrödinger equation. Each propagator holds
a borrowed `W` (`WFunction` or `WMatrix`), a step strategy and its own scratch buffers, and steps
the solution (`Ratio` for Numerov, `LogDeriv` for the log-derivative methods) with `step` or
`propagate_to`. Log-derivative propagators also count nodes and can report step-to-step
connection matrices to a watcher (for wavefunction reconstruction). The multi-channel loops
are allocation-free (faer + `cc_matrix_utils::faer` inverse/EVD routines).

**Depends on (internal):** `cc_math_utils` (Airy functions), `cc_matrix_utils[faer]` (only with
`multi_channel`) · **Used by:** `single_chan` (`single_channel`), `coupled_chan`
(`multi_channel`), `cc_calculations` (through `coupled_chan` re-exports)

Features: `single_channel` (default), `multi_channel` (faer; enables `single_channel`, since
`multi_channel::airy` uses `single_channel::airy::get_imbeddings`).

## Files

### `src/lib.rs`
Core types and traits shared by all propagators.
- `Repr` (marker trait), `Ratio<T>`, `LogDeriv<T>` — representation of the propagated solution.
- `Direction` (`Inwards`/`Outwards`), `Boundary<T>` — start radius, direction, value and
  derivative of the wavefunction.
- `Solution<R>` — current `r`, step `dr` (signed) and solution `sol`.
- `Propagator<R>` (trait) — `step`, `propagate_to(r)` (last step truncated to land on `r`).
- `Nodes(u64)`, `WithNodeCount` — accumulated node count.
- `ConnectionWatcher<T>`, `WithConnectionWatcher<'a, T>` — callback receiving, after each step,
  the end radius `r_n` and the connection `psi(r_{n-1}) = C_n psi(r_n)`; the watcher is borrowed
  for the propagator's lifetime.
- `WaveStorage<T>` — `ConnectionWatcher` that stores `rs` and cloned connections.
- `test_utils::propagate_recorded` (`cfg(test)`) — propagates with a `WaveStorage` attached and
  returns the cloned solution; shared by the single- and multi-channel tests.

### `src/step_strategy.rs`
Step-size rules; returned steps carry the sign of `dr_prev`.
- `ConstRefStepStrat` — `Fixed`, `LocalWavelength` (`λ / wave_ratio`, at most doubling, clamped
  to `[dr_min, dr_max]`), `Transitioned` (switch at `transition_point`). Init step is `dr_min`.
- `LinearRefStepStrat` — `Fixed`, `ErrorEstimated` (Airy error estimate from off-diagonal `W'`
  and `W''`, normalised by the average wave vector, growth ≤ 2, extra `(1 + dr/r)^3` inwards),
  `Transitioned`.

### `src/propagator_watcher.rs`
- `PropagatorWatcher<R>` (trait) — `init`/`before_step`/`after_step`/`finalize` hooks. Unused.

### `src/single_channel.rs` (feature `single_channel`)
- `WFunction` (trait) — `value(r)` of `W`.
- `SingleChanLogDerivPropagator<'a>` — blanket trait alias for `Propagator<LogDeriv<f64>> +
  WithNodeCount + WithConnectionWatcher`.
- `WaveStorage<f64>::reconstruct(wave_init, last_first)` — rebuilds the wavefunction at the
  stored radii; `wave_init` is the value at the first (or, with `last_first`, last) stored radius.
  The start radius of the propagation is not stored.
- `analytic_tests` (`cfg(test)`) — Numerov, log-derivative and Airy against analytic solutions:
  `W = -r` (Ai), free waves `k² - l(l+1)/r²` (phase recovered from the solution), zero-energy
  `1/r^n` (`J_ν`/`Y_ν` from dev-dependency `puruspe`). Airy variants are `#[ignore]`d (todo
  list).

### `src/single_channel/numerov.rs`
- `RatioNumerov` — renormalised Numerov (doi:10.1063/1.435384), `ConstRefStepStrat`, step
  halving/doubling; no node count.

### `src/single_channel/log_derivative.rs`
- `LogDerivative` — Manolopoulos-style log-derivative with constant reference potential at the
  half step; counts nodes.

### `src/single_channel/airy.rs`
- `AiryLogDerivative` — Airy (linear-reference) log-derivative with `LinearRefStepStrat`; counts
  nodes.
- `get_imbeddings(w_ref, w_deriv_ref, dr)` (`pub(crate)`) — Airy imbedding `y1`, `y23`, `y4`
  (doi:10.1063/1.4891809, App. A2); asymptotic expansions (`airy_x`, `airy_y` + power series)
  for `|x| ≥ 20`, otherwise moduli/phases from `cc_math_utils::airy::eval_airy`. Shared with the
  multi-channel Airy propagator.

### `src/multi_channel.rs` (feature `multi_channel`)
- `Matrix = Mat<f64>` — the matrix type of all multi-channel propagators (todo: backend-generic).
- `WMatrix<E>` (trait) — `size`, `value_inplace(r, &mut Mat)`.
- `LogDerivativePropagator<'a>` — blanket trait alias, as in single channel.
- `WaveStorage<Matrix>::reconstruct(wave_init, last_first)` — as in single channel; the
  first-to-last direction inverts each connection (allocating LU).

### `src/multi_channel/numerov.rs`
- `RatioNumerov` — matrix renormalised Numerov (doi:10.1063/1.436421) with halving/doubling;
  no node count. Not used outside the crate.

### `src/multi_channel/diabatic_log_derivative.rs`
- `DiabaticLogDerivative<'a, R, W>` — log-derivative in the diabatic basis, reference chosen by
  `R: LogDerivReference` (doi:10.1063/1.451472, step from doi:10.1016/0010-4655(94)90200-3).
- `LogDerivReference` (trait) — reference `W` and the `y1/4`, `y2/3` imbeddings.
- `Johnson` (zero reference) / `DiabaticManolopoulos` (diagonal of `W`); aliases
  `JohnsonLogDerivative`, `ManolopoulosLogDerivative`.
- `new(w, step, boundary)`, `from_log_derivative(w, step, solution, nodes)` — the latter is how
  `cc_calculations` switches propagators mid-run.
- `diag_mat_mul_inplace`, `mat_diag_mul_inplace`, `mat_diag_add/sub_inplace` (`pub(crate)`) —
  diagonal × matrix helpers reused by the other log-derivative propagators.

### `src/multi_channel/quasiadiabatic_log_derivative.rs`
- `QuasiAdiabaticLogDerivative` — Manolopoulos log-derivative in the local adiabatic basis
  (EVD of `W` at each half step); `solution_local` is propagated, `solution` is transformed back
  to the diabatic basis after `step`/`propagate_to`. `new`, `from_log_derivative`.

### `src/multi_channel/airy.rs`
- `AiryLogDerivative` — Airy log-derivative in the local adiabatic basis of `W` averaged over the
  two Gauss–Legendre points of the step; step size from `LinearRefStepStrat` computed for the
  next step (`dr_next`). `new`, `from_log_derivative`.
- `AiryLogDerivativeStep` — `pub` but only used internally.

## Conventions and invariants

- Equation: `psi'' + W psi = 0`, with `W > 0` in open (classically allowed) channels
  (`W = k^2` in the tests). The "sign change because of different convention" comments refer to
  the papers using `psi'' = W psi`.
- `dr` is signed; `Direction::Inwards` gives `dr < 0`. Step strategies return signed steps.
- Node counting: a node is counted when `Y + y1` has a negative eigenvalue (LDLᵀ inertia via
  `inverse_ldlt_inplace_nodes`); for inward steps the count is `dim - negative`.
- Connections: every propagator reports `C_n` at the step's end radius `r_n`; `C_n` maps the
  wavefunction at `r_n` to `r_{n-1}`. The adiabatic propagators transform it back to the diabatic
  basis before reporting. With `propagate_to(r_match)` the last stored radius is `r_match`, so
  `reconstruct(wave_at_match, true)` starts exactly at the matching point (bound states).
- Allocation: multi-channel steps reuse preallocated matrices and `MemBuffer`s; constructors
  and `WaveStorage` clones allocate. Single-channel Airy power series collect into `Vec`s.
- Symmetric matrices (log-derivative, `W`) are inverted with unpivoted LDLᵀ (see todo list).
- Downstream, `cc_calculations` uses the four multi-channel log-derivative propagators (via
  `from_log_derivative`); the Numerov propagators are only tested here.
