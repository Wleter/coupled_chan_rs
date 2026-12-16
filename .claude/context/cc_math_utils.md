<!-- synced: a2351d8 -->
# cc_math_utils

Foundation crate of scalar numerical routines: Riccati–Bessel and modified spherical Bessel
functions (asymptotic matching, S-matrix extraction), scaled Airy functions (Airy propagators),
Legendre polynomials, grid generation, Brent root finding, and approximate-equality macros used
by tests across the workspace. External: `puruspe`.

**Depends on (internal):** none · **Used by:** `cc_propagator` (Airy), `single_chan` and
`coupled_chan` (Bessel functions in `s_matrix.rs`), `cc_calculations` and `cc_problems`
(`brent_root_method`); dev only (`assert_approx_eq!`): `unit_systems`, `atomic_systems`,
`spin_algebra`, `cc_matrix_utils`.

**Features:** `faer`, `nalgebra`, `ndarray` (optional, off by default); only `faer` gates
anything, the `interpolations` module (MATH-1).

## Files

### `src/lib.rs`
Grids, root finding and test macros.
- `linspace(start, end, n)` (fn) — `n` evenly spaced points, endpoints included.
- `logspace(start, end, n)` (fn) — `n` points on `[10^start, 10^end]`, evenly spaced in the exponent.
- `RootError` (enum) — `NoConvergence` / `RootOutside`.
- `brent_root_method(lower, upper, f, err, max_iter)` (fn) — Brent's method on `[x, f(x)]` bracket ends; MOLSCAT-style step stop.
- `sort_secant` (private fn) — orders two bracket points so that `|f(b)| <= |f(a)|`.
- `assert_approx_eq!` (macro, exported) — scalar, `iter =>` and `mat =>` forms, optional message.
- `approx_eq!` (macro, exported) — `f64` approximate equality (see conventions).

### `src/bessel.rs`
Riccati–Bessel functions via three-term recurrences (A&S 10.1.19, 10.2.18).
- `riccati_j(n, x)` / `riccati_j_deriv(n, x)` — `x j_n(x)` and derivative (forward or Miller backward recurrence).
- `riccati_n(n, x)` / `riccati_n_deriv(n, x)` — `-x y_n(x)` and derivative.
- `ratio_riccati_i(n, x_1, x_2)` / `ratio_riccati_k(..)` — ratio of modified Riccati–Bessel `I` / `K` at two points, exponential factored out.
- `riccati_i_log_deriv(n, x)` / `riccati_k_log_deriv(n, x)` — log-derivatives of modified `I` / `K`.
- Private recurrence helpers `{forwards,backwards}_bessel_recurrence_deriv`, `{forwards,backwards}_mod_bessel_recurrence[_log_deriv]`.

### `src/airy.rs`
Scaled Airy functions, translated from MOLSCAT's `SCAIRY`.
- `AiryData` (struct) — reduced `Ai`, `Bi`, derivatives and `zeta`; `ai`, `bi`, `ai_deriv`, `bi_deriv`, `exponent`, `red_moduli_phase[_deriv]`.
- `eval_airy(x)` (fn) — dispatches to region-specific expansions (Taylor, polynomial fits, Chebyshev, asymptotic).
- Private: `horner`, `chebyshev_series`, expansion functions and coefficient tables.

### `src/legendre.rs`
- `legendre_polynomials(j, x)` (fn) — `P_0(x)..P_j(x)` by upward recurrence.
- `associated_legendre_polynomials(j, m, x)` (fn) — `P_l^m(x)` for `l = 0..=j`, Condon–Shortley phase included.
- `double_factorial(n)` (fn) — `n!!` as `f64`.
- `normalization(l, m)` (fn) — normalization factor of `P_l^m`.
- `negate_m` (private fn) — factor relating `P_l^{-m}` to `P_l^m`.

### `src/interpolations.rs` (feature `faer`)
Reproducing-kernel interpolation building blocks.
- `ReproducingKernel` (trait) — `value(x1, x2)`.
- `ReciprocalPowerKernel { m, n }` (struct) — reciprocal-power RKHS kernel (Ho & Rabitz 1996).
- `hyper_geometric_series` (private fn) — series coefficients for the kernel.

## Conventions and invariants

- All routines are scalar `f64`; only grids and Legendre functions allocate (returned `Vec`s).
- Riccati–Bessel convention: `n_n(x) = -x y_n(x)` (sign flipped relative to `y_n`).
- Airy values are stored in reduced (scaled) form; use the accessor methods.
- `approx_eq!`/`assert_approx_eq!` use a *relative* tolerance w.r.t. the first argument, *absolute*
  when either side is exactly zero; non-finite values only equal themselves, NaN never.
- Tests check closed forms and identities (Wronskians, orthonormality, region continuity, Brent
  roots); run with `--all-features` to include `interpolations`.
