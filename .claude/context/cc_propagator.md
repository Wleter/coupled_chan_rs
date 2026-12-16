<!-- synced: a64f731 -->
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
- `Propagator<R>` (trait) — `step`, `propagate_to(r)`. Log-derivative propagators land exactly
  on `r` (via `step_towards`); Numerov propagators step until they reach or pass `r` (`sol.r`
  may exceed it).
- `step_towards(r, r_target, dr)` (`pub(crate)`, feature `single_channel`) — step for
  `propagate_to`: lands on the target within `|dr|`, halves the remainder within `2 |dr|` (last
  step ≥ `|dr| / 2`). Used by all log-derivative propagators (Johnson, diabatic,
  quasi-adiabatic, both Airy).
- `Nodes(u64)`, `WithNodeCount` — accumulated node count.
- `ConnectionWatcher<T>`, `WithConnectionWatcher<'a, T>` — callback receiving, after each step,
  the end radius `r_n` and the connection `psi(r_{n-1}) = C_n psi(r_n)`; the watcher is borrowed
  for the propagator's lifetime.
- `WaveStorage<T>` — `ConnectionWatcher` that stores `rs` and cloned connections.
- `test_utils` (`cfg(test)`, feature `single_channel`), shared by the single- and multi-channel
  tests: `direction(r_start, r_end)`; `AnalyticChannel { w, wave }` with `linear(s, r_t)` (Airy),
  `free(k, l, eta)` (Riccati–Bessel), `power_law(n, r0)` (Bessel, hard wall), with
  `multi_channel` `closed(kappa, r0)` (`e^(kappa (r - r0))`), and the error scales
  `log_deriv(r)` (`max(|y|, √|W|)`), `ratio(r, dr)` (`max(|ratio|, 1)`), `amplitude(r)`
  (`√(psi² + psi'²/|W|)`), plus `zeros(r_a, r_b)` (sign changes on a 2000-point grid);
  `rotation()` / `rotate_diag(d1, d2)` (45° coupling, `multi_channel`).

### `src/step_strategy.rs`
Step-size rules; returned steps carry the sign of `dr_prev`.
- `ConstRefStepStrat` — `Fixed`, `LocalWavelength` (`λ / wave_ratio`, at most doubling, clamped
  to `[dr_min, dr_max]`), `Transitioned` (switch at `transition_point`). Init step is `dr_min`.
- `LinearRefStepStrat` — `Fixed`, `ErrorEstimated` (Airy error estimate from off-diagonal `W'`
  and `W''`, normalised by the average wave vector, growth ≤ 2, extra `(1 + dr/r)^3` inwards),
  `Transitioned`. The Airy propagators pass `|W''| ≈ 2 / dr_mid² |W_k - W_{k-1} - W'_k dr_mid|`
  from the reference `W`, `W'` of this and the previous step midpoint (zero for linear `W`, so
  steps grow to `dr_max`). The inward factor is meant for `r > |dr|` (inward propagation is
  for bound states at `r > 0`; the multi-channel Airy propagator is for the long range).
- `tests` — `Transitioned` selection for both strategies, both directions.

### `src/propagator_watcher.rs`
- `PropagatorWatcher<R>` (trait) — `init`/`before_step`/`after_step`/`finalize` hooks. Unused.

### `src/single_channel.rs` (feature `single_channel`)
- `WFunction` (trait) — `value(r)` of `W`.
- `SingleChanLogDerivPropagator<'a>` — blanket trait alias for `Propagator<LogDeriv<f64>> +
  WithNodeCount + WithConnectionWatcher`.
- `WaveStorage<f64>::reconstruct(wave_init, last_first)` — rebuilds the wavefunction at the
  stored radii; `wave_init` is the value at the first (or, with `last_first`, last) stored radius.
  The start radius of the propagation is not stored.
- `tests` (`cfg(test)`) — Numerov, log-derivative and Airy against `AnalyticChannel`s: linear
  `W` (Ai, turning point at 7), free waves `l = 0..=3` with four phases, zero-energy `1/r^4`,
  `1/r^6` (`puruspe`), all `r > 0` and in both directions. `check` compares the end solution
  (relative to the `log_deriv`/`ratio` scales), the wavefunction reconstructed from either end
  (relative to `amplitude`; Numerov's global phase error shows only here) and the node count
  against `zeros`. Steps `LocalWavelength { dr_min: 1e-4, dr_max: 1e-2, wave_ratio: 1000 }`,
  Airy `ErrorEstimated { tolerance: 1e-7, dr_min: 1e-3, dr_max: 1 }`. Also: Numerov step
  doubling from `dr_min = 1e-8` (inward, `dr = -6.5536e-4`, solution and wavefunction); Airy every `get_imbeddings` branch with one step
  (`test_airy_single_step_branches`), fixed steps in both directions (tolerance
  `1e-11 + 1e-13 / dr²`), `ErrorEstimated` growing to `dr_max` for linear `W` (W'' regression);
  fixed-step landing for constant `W` (`test_log_derivative_fixed_steps`); ignored
  `test_airy_node_count_long_steps` (todo list).
- Imbedding-type steps (log-derivative, Airy) and the Numerov ratio lose ~`ε / (dr |y|)` per
  step, so very small steps (and `dr_min`, especially in the long range) cost accuracy (todo
  list).

### `src/single_channel/numerov.rs`
- `RatioNumerov` — renormalised Numerov (doi:10.1063/1.435384), `ConstRefStepStrat`, step
  halving/doubling; no node count. State: `sol = F(r) / F(r - dr)`, `prev_sol` one step back,
  `F = (1 + dr² W / 12) psi`; the constructor gets `psi(r - dr)`, `psi(r - 2 dr)` from the
  boundary by `taylor_solution` (evaluates `W` at `r ± dr`, `r ± 2 dr`). Keeps `W` and `f`
  at `r`, `r - dr`, `r - 2 dr`; halving/doubling rebuild `f` from the stored `W` (only halving
  evaluates `W`, at the new midpoint) instead of rescaling `f`, whose `dr² W / 12` part is
  rounded at small `dr`.
- `w_derivatives(w, h)`, `taylor_solution(w_derivatives, value, derivative, shifts, mul)`
  (`pub(crate)`, generic over `f64`/`Matrix`) — `W^(0..=4)` by five-point central differences;
  order-12 Taylor series of `psi'' = -W psi` (higher `W` derivatives taken as zero). Shared with
  the multi-channel Numerov.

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
- `tests` (`cfg(test)`) — all five multi-channel propagators against two `AnalyticChannel`s
  coupled by the constant rotation `U`: `W = U diag(w_1, w_2) Uᵀ`, compared in the basis of `U`
  (diagonal relative to the channel scales, off-diagonal must vanish), in both directions, with
  reconstruction of the eigenchannel solutions `U e_i psi_i` (only the open channel, from the
  end, when a channel is closed throughout; the other directions are unstable) and node counts
  (`zeros` of both channels). Cases: two linear channels with different turning points, free
  waves (different `k`, `l`, phase) also with a closed channel growing in the propagation
  direction, power laws `1/r^4` + `1/r^6` from 0.275 to 30. Steps `LocalWavelength { dr_min:
  1e-3, dr_max: 0.1, wave_ratio: 100 }` (errors ~1e-5), Airy `dr_max: 0.5` (shorter than half a
  wavelength, see the node-count todo; errors ~1e-8); quasi-adiabatic is worst (3e-5) for a pair
  with an exact eigenvalue crossing. Also: Numerov step doubling from `dr_min = 1e-8`, fixed-step landing
  (Manolopoulos diagonal / quasi-adiabatic coupled constant `W`), Airy W'' regression,
  `test_from_log_derivative` (Manolopoulos to 15, then each log-derivative propagator via
  `from_log_derivative` to 40, checking solution and node count).

### `src/multi_channel/numerov.rs`
- `RatioNumerov` — matrix renormalised Numerov (doi:10.1063/1.436421) with halving/doubling;
  no node count. Not used outside the crate. Start as in single channel (`sol = F(r) F(r -
  dr)^-1`, Taylor start on matrices) and the same stored `W`/`f` scheme, with matrix swaps
  instead of allocations.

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
  `inverse_ldlt_inplace_nodes`); for inward steps the count is `dim - negative`. At most one
  node per channel and step (wrong for Airy steps longer than half a wavelength, todo list).
- Connections: every propagator reports `C_n` at the step's end radius `r_n`; `C_n` maps the
  wavefunction at `r_n` to `r_{n-1}`. The adiabatic propagators transform it back to the diabatic
  basis before reporting. With `propagate_to(r_match)` the last stored radius is `r_match`, so
  `reconstruct(wave_at_match, true)` starts exactly at the matching point (bound states).
- Allocation: multi-channel steps reuse preallocated matrices and `MemBuffer`s; constructors
  and `WaveStorage` clones allocate. Single-channel Airy power series collect into `Vec`s.
- Symmetric matrices (log-derivative, `W`) are inverted with unpivoted LDLᵀ (see todo list).
- Downstream, `cc_calculations` uses the four multi-channel log-derivative propagators (via
  `from_log_derivative`); the Numerov propagators are only tested here.
