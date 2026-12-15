<!-- synced: 6f2226d -->
# single_chan

Single-channel collision physics on top of `cc_propagator::single_channel`: the `Interaction`
trait and potential implementations, the `CollisionWFunction` that turns an interaction into the
propagators' `W(r)`, and S-matrix extraction from a propagated solution. Re-exports
`cc_propagator` and its `single_channel` module.

**Depends on (internal):** `cc_propagator[single_channel]`, `cc_math_utils` (Riccati–Bessel),
`cc_qol_utils` (`Pair`, `Composite`) · **Used by:** `coupled_chan` (re-exports
`single_chan::interaction::*`); other crates reach it only through `coupled_chan`.

External: `num-complex`, `spline-interpolation` (author's git repo, re-exported from
`interaction::interpolated`).

## Files

### `src/lib.rs`
- Modules `interaction`, `s_matrix`; `pub use cc_propagator::single_channel::*` and
  `cc_propagator`.

### `src/interaction.rs`
- `AsymptoteDep` (enum) — large-`r` behaviour of a potential: `Const`, `ExpVanishing`,
  `PowerLawVanishing(n)`, `Growing`, `Other`, `Unknown`. Private `rank()` orders by how slowly
  the potential vanishes (`Const < ExpVanishing < PowerLawVanishing(large n) < … <
  PowerLawVanishing(0) < Growing`), `PartialOrd` compares ranks; `Other`/`Unknown` are
  incomparable (`None`). Private `slowest(a, b)` — the slower one; incomparable gives `Unknown`
  if either is `Unknown`, else `Other`.
- `Interaction` (trait) — `value(r)` of `V(r)` and `asymptote_dep()`.
- `impl Interaction for Pair<P, V>` and `Composite<P>` — sum, asymptote folded with `slowest`
  (`Composite` starts from `Const`).
- `NullInteraction` (struct) — `V = 0`.
- `RedCentrifugal(u32)` (struct, private field) — `l(l+1)/r²` as a `WFunction`; `new(l)`,
  `l()`; `value` is 0 for `l = 0` (also at `r = 0`).
- `CollisionWFunction<I>` (struct) — `W(r) = 2m (E - V(r)) - l(l+1)/r²`; `new(interaction, mass,
  energy, l)`, `l()`, `value_interaction(r)` (without centrifugal term),
  `interaction_asymptote_dep()`.
- `DynInteraction` (struct) — `Arc<dyn Interaction + Send + Sync>`, cloneable type erasure.

### `src/interaction/dispersion.rs`
- `PowerLaw { d0, n }` — `d0 r^n`; asymptote from the sign of `n` (and `Const` if `d0 == 0`),
  `PowerLawVanishing(|n|)` saturating at `u8::MAX`.
- `ExpLaw { d, exponent, r_offset }` — `d e^{-exponent (r - r_offset)}`.
- `AnalyticInteraction { power_law, exponent_law }` — sum of power laws times sum of exponential
  laws (either factor omitted when its `Composite` is empty).
- `lennard_jones(d6, r6)` (fn) — Lennard-Jones 12-6 as `Composite<PowerLaw>` with well depth
  `d6` at `r6`.

### `src/interaction/func_potential.rs`
- `FuncPotential<F>` — wraps a closure; `new(f, dep)` or `new_unknown(f)`.

### `src/interaction/interpolated.rs`
- `InterpolatedPotential(UniformSpline)` — spline potential, asymptote `Unknown`.
- `Transitioned<P, V, F> { near, far, transition }` — `(1 - a) near + a far` with
  `a = transition(r)` asserted in `[0, 1]`; asymptote of `far`.
- `sin_transition(a, b)` (fn) — smooth step from 0 at `r <= a` to 1 at `r >= b`
  (`1/2 + 1/4 sin(x)(3 - sin² x)`).

### `src/interaction/morse_long_range.rs`
- `MorseLongRangeBuilder` — MLR potential parameters (`d0`, `r_e`, power-law `tail`, optional
  `p`, `q`, `r_ref`, Douketis damping `rho`, `betas`); `new` asserts a non-empty vanishing tail,
  `set_params(p, q, r_ref, rho)`, `set_betas`, `build` (`expect`s `p`, `q`, `r_ref`; computes
  `b_inf = ln(2 d0 / u_LR(r_e))`).
- `MorseLongRange` — `V(r) = d0 (1 - u_LR(r)/u_LR(r_e) e^{-β(r) y_p(r; r_e)})² - d0`, so
  `V → 0` at large `r`; asymptote of the slowest tail term. Private `douketis_damping` —
  `[1 - exp(-3.30 ρr/m - 0.423 (ρr)²/√m)]^(m-1)` (Le Roy et al. 2011).

### `src/interaction/scaled.rs`
- `Scaled<I> { scaling, interaction }` — `scaling · V`; `new` (scaling 1), `scale` (multiply),
  `set_scaling`. Asymptote: `Const` for zero scaling, otherwise that of the inner interaction
  (`AsymptoteDep` classifies `|V|`, so the sign doesn't matter).

### `src/s_matrix.rs`
- `SValue { value: Complex64, momentum }` — single-channel `S = (1 + iK)/(1 - iK)` and `k`.
  - `from_ratio(sol, w_function)` — from a Numerov `Ratio` solution: converts `F` ratio to the
    wavefunction ratio `ψ(r)/ψ(r - dr)` and matches to Riccati–Bessel `ĵ_l`, `n̂_l` at the two
    radii.
  - `from_log_deriv(sol, w_function)` — matches the log-derivative to `ĵ_l`, `n̂_l` at `r`.
  - Both use `k = sqrt(W_interaction(r))` at the final radius, panic if it is NaN ("closed
    channel") or if the interaction asymptote is `WrongDependence`.
  - Both build `S` through private `s_from_k_parts(a, b)` = `(b - ia)/(b + ia)` for `K = -a/b`
    (finite `S = -1` at `K = ±∞`). Tested with exact free-wave inputs; propagation accuracy is
    tested in `cc_propagator`.
  - `scattering_length()` — `(1 - S) / (ik (1 + S))`; `elastic_cross_sect()` — `π/k² |1 - S|²`.
- `ScatteringSuitable` (enum, `Error`) — `WrongDependence` / `UnknownSuitability`.
- `scattering_suitable(dep)` (fn) — `Ok` for `Const`, `ExpVanishing`, `PowerLawVanishing(n > 2)`.

## Conventions and invariants

- Units are whatever the caller uses consistently (atomic units in practice): `W = 2m(E - V) -
  l(l+1)/r²` with reduced mass `m`, `ħ = 1`.
- Riccati–Bessel convention of `cc_math_utils`: `n̂_l = -x y_l`; `K` and `S` follow from it.
- Cross sections are single-partial-wave `π/k² |…|²` without `(2l+1)` or identical-particle
  factors.
- S-matrix extraction assumes the potential has (nearly) reached its asymptote at the final
  radius; `k` is evaluated there, not from the asymptotic energy.
