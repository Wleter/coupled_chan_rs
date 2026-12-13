<!-- synced: a2351d8 -->
# cc_math_utils

Foundation crate of scalar numerical routines: Riccati–Bessel and modified spherical Bessel
functions (used for asymptotic matching and S-matrix extraction), scaled Airy functions (for Airy
propagators), Legendre polynomials, grid generation, Brent root finding, and approximate-equality
macros used by tests across the workspace. No internal dependencies; external: `puruspe`.

**Depends on (internal):** none · **Used by:** `cc_propagator` (Airy, tests), `single_chan` and
`coupled_chan` (Bessel functions in `s_matrix.rs`), `cc_calculations` and `cc_problems`
(`brent_root_method`), `unit_systems` and `atomic_systems` (dev: `assert_approx_eq!`).

**Features:** `faer`, `nalgebra`, `ndarray` (optional deps, all off by default). Only `faer` gates
anything: the `interpolations` module.

## Files

### `src/lib.rs`
Crate root: module declarations, grids, root finding and test macros.
- `linspace(start, end, n)` (fn) — `n` evenly spaced points on `[start, end]`, endpoints included.
- `logspace(start, end, n)` (fn) — `n` points on `[10^start, 10^end]`, evenly spaced in the exponent.
- `RootError` (enum) — `NoConvergence` / `RootOutside`; implements `Display` and `Error`.
- `brent_root_method(lower, upper, f, err, max_iter)` (fn) — Brent's method on a bracket given as
  `[x, f(x)]` pairs; returns `Result<f64, RootError>`. Returns a bracket end where `f` is exactly
  zero, `RootOutside` if the ends have the same sign (or NaN). Stops when the bracket is narrower
  than `err` (returns the end with smaller `|f|`) or, as in MOLSCAT, when a step is smaller than
  `err` (returns the unevaluated step). The step stop saves evaluations at simple roots but is
  inaccurate at multiple (flat) roots. Sign tests and the interpolation use sign comparisons and
  ratios, so tiny function values do not underflow.
- `sort_secant` (private fn) — orders two bracket points so that `|f(b)| <= |f(a)|`.
- `assert_approx_eq!` (macro, exported) — panics unless `approx_eq!` holds; forms for scalars,
  `iter =>` (slices/arrays/vecs, checks lengths) and `mat =>` (anything with `nrows`/`ncols`/
  `[(i, j)]`, checks shapes). All accept an optional `assert_eq!`-style message
  (`"fmt", args…`), evaluated only on failure; `iter`/`mat` append the failing index.
- `approx_eq!` (macro, exported) — `f64` check: relative `|x - y| <= |x| err`, absolute
  `|x - y| <= err` if either side is zero; non-finite values only equal themselves, NaN never.

### `src/bessel.rs`
Riccati–Bessel functions via three-term recurrences (Abramowitz & Stegun 10.1.19, 10.2.18).
- `riccati_j(n, x)` / `riccati_j_deriv(n, x)` — `x j_n(x)` (and derivative); forward recurrence
  for `n <= x`, backward (Miller) recurrence for `n > x` (private `riccati_j_recurrence_deriv`).
- `riccati_n(n, x)` / `riccati_n_deriv(n, x)` — `-x y_n(x)` (and derivative); forward recurrence.
- `ratio_riccati_i(n, x_1, x_2)` — ratio of modified Riccati–Bessel `I` at two points, with the
  exponential factored out to avoid overflow.
- `ratio_riccati_k(n, x_1, x_2)` — same for `K`.
- `riccati_i_log_deriv(n, x)` / `riccati_k_log_deriv(n, x)` — log-derivatives of the modified
  Riccati–Bessel `I` and `K`.
- Private recurrence helpers: `{forwards,backwards}_bessel_recurrence_deriv`,
  `{forwards,backwards}_mod_bessel_recurrence[_log_deriv]`; backward variants start at
  `n + ceil(x) + DELTA` with `DELTA = 30`.

### `src/airy.rs`
Scaled Airy functions, translated from MOLSCAT's `SCAIRY` routine.
- `AiryData` (struct) — reduced values `red_ai`, `red_bi` and their derivatives plus the phase/exponent
  `zeta`; fields are private.
  - `ai`, `bi`, `ai_deriv`, `bi_deriv` — reconstruct the full values from the reduced ones.
  - `exponent` — `|zeta|`.
  - `red_moduli_phase` / `red_moduli_phase_deriv` — modulus and phase of the reduced functions
    (trigonometric for `x < 0`, hyperbolic for `x >= 0`).
- `eval_airy(x)` (fn) — dispatches to region-specific expansions: `|x| <= 0.025` Taylor,
  `(0.025, 4.5)`, `[4.5, 9)`, `>= 9` polynomial fits, `[-5, -0.025)` Chebyshev series, `< -5`
  asymptotic form.
- Private: `horner`, `chebyshev_series`, expansion functions and coefficient tables (`RED_*`, `F_*`, `G_*`).

### `src/legendre.rs`
- `legendre_polynomials(j, x)` (fn) — `P_0(x)..P_j(x)` by upward recurrence.
- `associated_legendre_polynomials(j, m, x)` (fn) — `P_l^m(x)` for `l = 0..=j` (zeros below `|m|`,
  so all zeros if `|m| > j`), Condon–Shortley phase included; negative `m` handled via `negate_m`.
- `double_factorial(n)` (fn) — `n!!` as `f64`; asserts `n < 100`.
- `normalization(l, m)` (fn) — `sqrt((l + 1/2) (l - m)! / (l + m)!)`, the normalization factor of `P_l^m`.
- `negate_m` (private fn) — factor relating `P_l^{-m}` to `P_l^m`.

### `src/interpolations.rs` (feature `faer`)
Reproducing-kernel interpolation building blocks.
- `ReproducingKernel` (trait) — `value(x1, x2)`.
- `ReciprocalPowerKernel { m, n }` (struct) — reciprocal-power RKHS kernel (Ho & Rabitz 1996)
  built from a hypergeometric series; prefactor `n² B(m+1, n)` from factorials; `new` asserts `n > 0`.
- `hyper_geometric_series` (private fn) — series coefficients for the kernel.

## Conventions and invariants

- All routines are scalar `f64`; no allocation except the `Vec`s returned by grids and Legendre functions.
- Riccati–Bessel conventions: `n_n(x) = -x y_n(x)` (sign flipped relative to `y_n`).
- Airy values are returned in reduced (scaled) form to avoid overflow; use the accessor methods
  rather than the raw fields.
- `assert_approx_eq!`/`approx_eq!` use a *relative* tolerance with respect to the first argument,
  switching to an *absolute* one when either side is exactly zero.
- `interpolations` is gated behind the `faer` feature even though it does not use `faer`, and no
  crate in the workspace currently enables that feature.
- Tests (per `references/testing.md` of the workflow skill) check closed forms (A&S, DLMF, Ho &
  Rabitz) and identities: Riccati–Bessel and Airy Wronskians, Legendre orthonormality,
  log-derivative vs. ratio consistency, Airy continuity across expansion regions, Brent accuracy
  on flat and tiny-valued roots. Run with `--all-features` to include `interpolations`.
