<!-- synced: 356da96 -->
# single_chan

Single-channel collision physics on top of `cc_propagator::single_channel`: the `Interaction`
trait and potential implementations, the `CollisionWFunction` that turns an interaction into the
propagators' `W(r)`, and S-matrix extraction from a propagated solution. Re-exports
`cc_propagator` and its `single_channel` module.

**Depends on (internal):** `cc_propagator[single_channel]`, `cc_math_utils` (Riccati–Bessel, Brent) ·
**Used by:** `coupled_chan` (re-exports
`single_chan::interaction::*`); other crates reach it only through `coupled_chan`.

External: `num-complex`, `spline-interpolation` (author's git repo, re-exported from
`interaction::interpolated`).

## Files

### `src/lib.rs`
- Modules `bound`, `interaction`, `s_matrix`; `pub use cc_propagator::single_channel::*` and `cc_propagator`.

### `src/bound.rs`
- Bound-state search shared by single- and multi-channel problems (RM-1 5c); module docs with a `no_run` energy-search example; re-exports `region`, `search`, `single`, `wave`.

### `src/bound/region.rs` (shared with `coupled_chan`)
- `BoundRegion` — radii plus `cc_propagator::BoundaryCondition` at `r_min` (`inner`) and `r_max` (`outer`); — `new(r_min, r_match, r_max) -> Result<_, InvalidRegion>` (finite, increasing), `with_boundaries(inner, outer)`, getters.
- `InvalidRegion([f64; 3])` (`Error`).

### `src/bound/wave.rs` (shared with `coupled_chan`)
- `WaveFunction<T> { distances, values }` — `join_at_match(outward, inward)` (halves as `WaveStorage::reconstruct(_, true)` returns them, matching point kept once; panics on mismatched lengths or start radii), `integral(density)` (trapezoid); `WaveFunction<f64>::normalized`; `WaveFunction<Vec<f64>>::normalized` (summed over channels) and `occupations` (per-channel `∫ psi_i^2`).

### `src/bound/single.rs`
- `SingleChanMismatch` — `value() = Y_out - Y_in` at `r_match`, `propagated_nodes()`; `Mismatch` with `nodes = propagated + (value < 0)`, root value when `propagated == target`.
- `BoundSetup<P> { region, outwards, inwards }` — `new`, `region`; for `P: SingleChanLogDerivMethod` (from `cc_propagator::single_channel`): `mismatch(w)`, `wave_function(w)` (halves scaled to 1 at `r_match`, normalised; radii are step ends without `r_min`/`r_max`), private `propagate(w, watchers)`.
- Tests: Morse levels (`dr = 0.01` Johnson, error ≤ 2.6e-9, `dr^4` convergence ratio 15–17); Brent vs bisection (37 vs 172 evaluations); Morse wave functions (sign changes = nodes, ground state vs analytic to 2.4e-9); box with `Set` conditions (exact, rounding only; zero value at `r_min` because of PROP-18).

### `src/bound/search.rs`
- `Mismatch` (trait) — matching result at one parameter `p`: `nodes()` (states on the falling side of `p`) and `root_value(target)` (positive on the `N = target` side of the state, negative on `N = target + 1`, `None` if unavailable).
- `SearchMethod` — `Brent { max_iter }` (default 30: bisection on node count until the ends bracket with correct signs, then `brent_root_method`) / `Bisection`.
- `NodeRange` — `Between(min, max)` inclusive, `Lowest(n)`, `Highest(n)`; private `restrict` (empty, not underflowing, when out of range).
- `StateOrder` — `Ascending` (default) / `Descending`.
- `BoundState { nodes, parameter }`.
- `BoundSearch` — `new(range, tolerance) -> Result` (finite range, finite positive tolerance), `with_method`, `with_node_range`, `with_order`, `find(FnMut(f64) -> M) -> BoundStates` (evaluates the range ends eagerly).
- `BoundStates<M, F>` — lazy `Iterator<Item = Result<BoundState, BoundSearchError>>`; private `bisect` (shared by both methods, stop condition as closure) and `brent` (a missing root value during Brent returns 0 so it stops, then `LostBracket`).
- `Brackets<M>` (private) — arena of evaluated points with per-target `lower`/`upper` closest-point indices; `insert`, `bracket(target)`.
- `BoundSearchError` — `InvalidRange`, `InvalidTolerance`, `Root { nodes, error: RootError }`, `LostBracket { nodes }`.
- Tests: model mismatch `-tan(pi phase)` with states at integer phase; Brent/bisection accuracy (tolerance, tolerance/2), falling node count and both orders, node ranges, no states, lost bracket, Brent non-convergence, constructor errors.

### `src/interaction.rs`
- `AsymptoteDep` (enum) — large-`r` behaviour (`Const`, `ExpVanishing`, `PowerLawVanishing(n)`, `Growing`, `Other`, `Unknown`); `PartialOrd` by vanishing speed.
- `slowest(a, b)` (private fn) — combines asymptotes of summed interactions.
- `Interaction` (trait) — `value(r)` of `V(r)` and `asymptote_dep()`.
- `Pair<P, V> { first, second }`, `Composite<P> { components: Vec<P> }` (structs) — sums of two / any number of terms; `Interaction` impls here (asymptote folded with `slowest`), `RCoupling` impls in `coupled_chan`.
- `NullInteraction` (struct) — `V = 0`.
- `RedCentrifugal(u32)` (struct) — `l(l+1)/r²` as a `WFunction`.
- `CollisionWFunction<I>` (struct) — `W(r) = 2m (E - V(r)) - l(l+1)/r²`; `new(interaction, mass, energy, l)`, `value_interaction`.
- `DynInteraction` (struct) — `Arc<dyn Interaction + Send + Sync>` type erasure.

### `src/interaction/dispersion.rs`
- `PowerLaw { d0, n }` — `d0 r^n`.
- `ExpLaw { d, exponent, r_offset }` — `d e^{-exponent (r - r_offset)}`.
- `AnalyticInteraction { power_law, exponent_law }` — sum of power laws times sum of exponential laws.
- `lennard_jones(d6, r6)` (fn) — LJ 12-6 as `Composite<PowerLaw>` with well depth `d6` at `r6`.

### `src/interaction/func_potential.rs`
- `FuncPotential<F>` — wraps a closure; `new(f, dep)` or `new_unknown(f)`.

### `src/interaction/interpolated.rs`
- `InterpolatedPotential(UniformSpline)` — spline potential, asymptote `Unknown`.
- `Transitioned<P, V, F> { near, far, transition }` — `(1 - a) near + a far`, `a = transition(r) ∈ [0, 1]`.
- `sin_transition(a, b)` (fn) — smooth step from 0 at `r <= a` to 1 at `r >= b`.

### `src/interaction/morse_long_range.rs`
- `MorseLongRangeBuilder` — MLR parameters (`d0`, `r_e`, tail, `p`, `q`, `r_ref`, damping `rho`, `betas`); `build`.
- `MorseLongRange` — MLR potential with Douketis damping (private `douketis_damping`) (SCH-1).

### `src/interaction/scaled.rs`
- `Scaled<I> { scaling, interaction }` — `scaling · V`; `new`, `scale`, `set_scaling`.

### `src/s_matrix.rs`
- `SValue { value: Complex64, momentum }` — single-channel `S` and `k`; `from_ratio` (Numerov `Ratio`), `from_log_deriv`.
- `s_from_k_parts(a, b)` (private fn) — shared `S` construction for `K = -a/b`.
- `SValue::scattering_length`, `SValue::elastic_cross_sect`.
- `ScatteringSuitable` (enum, `Error`) — `WrongDependence` / `UnknownSuitability`.
- `scattering_suitable(dep)` (fn) — `Ok` for `Const`, `ExpVanishing`, `PowerLawVanishing(n > 2)`.

## Conventions and invariants

- Units are whatever the caller uses consistently (atomic units in practice), `ħ = 1`, `m` the
  reduced mass.
- `MorseLongRange` is shifted so `V → 0` at large `r`.
- `AsymptoteDep` classifies `|V|`, so sign and nonzero scaling don't change it.
- Riccati–Bessel convention of `cc_math_utils`: `n̂_l = -x y_l`; `K` and `S` follow from it.
- Cross sections are single-partial-wave `π/k² |1 - S|²` without `(2l+1)` or identical-particle
  factors.
- S-matrix extraction takes `k = sqrt(W_interaction)` at the final radius (assumes the asymptote
  is reached) and panics in a closed channel or for a `WrongDependence` asymptote.
- `s_matrix.rs` tests use exact free-wave inputs; propagation accuracy is tested in `cc_propagator`.
