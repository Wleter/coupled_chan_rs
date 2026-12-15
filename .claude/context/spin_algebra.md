<!-- synced: 35fa421 -->
# spin_algebra

Angular-momentum algebra for writing spin and rotational matrix elements. It provides spin
state types (`Spin`, `SpinPair`, `SpinPairMag`, `Angular`) that can be used as `hilbert_space`
subspace elements, functions that build coupled bases, and in `ops` the elementary spin
operators plus the Wigner–Eckart / recoupling factors (3j/6j/9j) used in `atomic_systems`
operators. Built on the author's `clebsch-gordan` crate, which it re-exports in full
(`spin_algebra::{HalfU32, HalfI32, hu32!, hi32!, wigner_3j, wigner_6j, wigner_9j,
clebsch_gordan, …}`).

**Depends on (internal):** `hilbert_space` (only `operator::Braket`; no matrix features); dev: `cc_math_utils` (`assert_approx_eq!`) ·
**Used by:** `atomic_systems` (all bases and operators), `cc_system` (`orbital_basis.rs`:
`Angular`, `angular_range`, `get_spin_basis`), `cc_problems`, `benches`.

**Features:** none.

## Files

### `src/lib.rs`
Spin types, traits, the `spin!` constructor macro and basis builders. `pub use clebsch_gordan::*`.
- `SpinType` (enum) — `Fermionic` / `Bosonic`.
- `SpinMagLike` (trait) — has a spin magnitude `s() -> HalfU32`. Provided methods: `spin_type`
  (from the parity of `2s`), `squared` = `s(s+1)`, `dim` = `2s+1`. Implemented for `HalfU32`,
  `u32`, `Spin`, `SpinPairMag`, `SpinPair`, `Angular`. Its supertraits (`Copy + Debug + Send +
  Sync + 'static`) make every implementor a valid `hilbert_space` subspace element.
- `SpinLike` (trait, `: SpinMagLike`) — adds a projection `m() -> HalfI32`; `phase_factor` =
  `(-1)^(s-m)`.
- `Spin` (struct) — `|s m⟩` (`pub s: HalfU32`, `pub m: HalfI32`); `new`, `zero`.
- `SpinPairMag<S, I>` (struct) — coupled magnitude `(s1, s2) S` without a projection
  (`pub pair`, `pub summed`). `SpinMagLike` gives `S`.
- `SpinPair<S, I>` (struct) — coupled state `|(s1, s2) S M⟩` (`pub pair`, `pub spin: Spin`);
  `as_spin_pair_mag` drops `M`. `S`/`I` can themselves be `SpinPairMag`, so coupling trees nest.
- `spin!` (macro, exported) — shorthand for nested coupled states. `spin!(s, m)` → `Spin`,
  `spin!((a, b), S)` → `SpinPairMag`, `spin!((a, b), S, M)` → `SpinPair`. A parenthesised
  sub-pair recurses; all paths are `$crate::`-qualified.
- `get_spin_basis(s)` / `get_spin_basis_iter(s)` (fns) — `|s m⟩` for `m = -s..=s` in ascending
  order.
- `get_summed_spin_basis(s1, s2)` (fn) — `|S M⟩` for all `S` in `|s1-s2|..=s1+s2`. Unused.
- `coupled_spin_range(s1, s2)` (private fn) — iterator over `S` in `|s1-s2|..=s1+s2`; shared by the
  coupled-basis builders.
- `get_spin_pair_magnitudes(s1s, s2s)` (fn) — every allowed `(s1, s2) S`, with `s1` outermost,
  then `s2`, then ascending `S`.
- `get_spin_pair_basis(mags)` (fn) — expands each `SpinPairMag` into `SpinPair`s with `M`
  ascending.

### `src/angular.rs`
- `Angular` (struct) — orbital/rotational `|l m⟩` (`pub l: HalfU32`, `pub m: HalfI32`), meant to
  hold integers. Provides `new(u32, i32)`, `l_value`, `m_value`, and `SpinMagLike`/`SpinLike`.
  `From<Spin>` asserts integer values (panics otherwise); `Into<Spin>` is also implemented.
- `angular_range(l_max)` (fn) — `Angular(l, 0)` for `l = 0..=l_max`. Used as the `l`-list of
  partial waves in `cc_system::orbital_basis`. `m` is a placeholder.

### `src/ops.rs`
Matrix-element functions. The module doc (`//!`) states the notation and conventions (3j/6j/9j
notation, coupling order, Wigner–Eckart, scalar/tensor products) without implementation details. Each formula function documents its equation
in one-line ASCII and cites Varshalovich–Moskalev–Khersonskii ("VMK"); the `Eq. (TODO)` numbers
are still to be filled in by the author. Each takes `Braket`s of spin types and returns `f64`; non-allowed
transitions give `0.0`.
- Elementary: `s_squared`, `proj_z`, `ladder_plus` (`⟨m+1|S₊|m⟩`), `ladder_minus`, and `dot`
  (`S₁·S₂ = Sz Sz + ½(S₊S₋ + S₋S₊)` in an uncoupled basis). Only `dot` is used downstream.
- `clebsch_gordan_coef(s1, s2, s3)` — `⟨s1 m1; s2 m2 | s3 m3⟩`.
- `triangle_condition(s1, s2, s3)` — triangle inequality plus integer-sum check.
- `wigner_eckart_factor(braket, k_q)` — `(-1)^(s'-m') (s' k s; -m' q m)`. Multiply by a reduced
  element to get `⟨s'm'|T^k_q|s m⟩`.
- `red_first_subsystem_mel_factor(braket<SpinPairMag>, k)` /
  `red_second_subsystem_mel_factor(..)` — the 6j recoupling factor for a rank-`k` operator acting on
  the first/second spin of a coupled pair (Edmonds 7.1.7/7.1.8, including `√((2S+1)(2S'+1))`).
  Zero unless the spectator spin matches.
- `wigner_eckart_dot_product_factor(braket<SpinPair>, k)` — `⟨(s1's2')SM|T^k(1)·U^k(2)|(s1s2)SM⟩`
  factor (Edmonds 7.1.6), diagonal in `S, M`. `red_dot_product_factor(braket<SpinPairMag>, k)` is
  the same times `√(2S+1)` (reduced form).
- `red_tensor_product_factor(braket<SpinPairMag>, k1, k2, k)` —
  `√((2S+1)(2S'+1)(2k+1)) × 9j` (Edmonds 7.1.5).
- `dot_product_separation(s1, s2, k, t1, t2)` / `tensor_product_separation(s1, s2, k1, k2, kq, t1,
  t2)` — evaluate `T·U` or `[T⊗U]^k_q` in an uncoupled basis. The caller supplies the per-spin
  elements as closures of `q`, and the function picks the single contributing `q1`/`q2` from `Δm`;
  zero unless each is a valid rank component (private `is_tensor_component`: `|q| <= k`, `k - q`
  integer).
- Reduced elements: `red_id_mel` = `√(2s+1)` (unused downstream), `red_spin_mel` =
  `√(s(s+1)(2s+1))`, `red_harmonics_mel` = `⟨l'‖Y^k‖l⟩` (unused), `red_reduced_harmonics_mel` =
  `⟨l'‖C^k‖l⟩` = `(-1)^{l'} √((2l'+1)(2l+1)) (l' k l; 0 0 0)`.

## Conventions and invariants

- All spins are stored doubled (`HalfU32`/`HalfI32`), and phases use `double_value() / 2`. Every
  phase exponent therefore relies on the sum being an integer. That holds for physical
  (triangle-satisfying) arguments; otherwise the integer division silently truncates.
- Wigner–Eckart convention: `⟨s'm'|T^k_q|s m⟩ = (-1)^(s'-m') (s' k s; -m' q m) ⟨s'‖T^k‖s⟩`
  (Edmonds). Reduced elements (`red_*`) follow this convention.
- Coupling order is `|(s1 s2) S⟩` with the first pair element coupled first. The phases of the
  recoupling functions depend on this order, so swapping `pair.0`/`pair.1` changes signs.
- Typical use (`atomic_systems`): `wigner_eckart_factor(f, k_q) * red_*_subsystem_mel_factor(
  f.map(as_spin_pair_mag), k) * red_spin_mel(s)` inside `operator_mel!`.
- The `angular` types assume integer `l`, `m`. `HalfU32` storage would allow half-integers, and only
  `From<Spin>` checks.

## Tests

`ops.rs` tests check each theorem factor on grids of brakets (single spins up to 3/2, pairs
`{1/2, 1, 3/2} × {1/2, 1}`) against elementary references: spherical components of `S` from
`proj_z`/`ladder_*`, and coupled-basis elements built from uncoupled ones with Clebsch–Gordan sums
(test helper `coupled_mel`). Harmonics are checked against the closed form of `<l' m|cos θ|l m>`.
