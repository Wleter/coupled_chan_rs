<!-- synced: 7f4da43 -->
# spin_algebra

Angular-momentum algebra for spin and rotational matrix elements: spin state types (`Spin`,
`SpinPair`, `SpinPairMag`, `Angular`) usable as `hilbert_space` subspace elements, coupled-basis
builders, and in `ops` elementary spin operators plus Wigner–Eckart / recoupling factors
(3j/6j/9j). Built on the author's `clebsch-gordan` crate, re-exported in full (`HalfU32`,
`HalfI32`, `hu32!`, `hi32!`, `wigner_3j`, …).

**Depends on (internal):** `hilbert_space` (`operator::Braket`; with `faer` also the RM-1
factor-space API); dev: `cc_math_utils` · **Used by:** `atomic_systems`, `cc_system`
(`Angular`, `angular_range`, `get_spin_basis`), `cc_problems`, `benches`.

**Features:** `faer` — enables `hilbert_space/faer` and the `coupling` module.

## Files

### `src/lib.rs`
Spin types, traits, the `spin!` macro and basis builders; `pub use clebsch_gordan::*`.
- `SpinType` (enum) — `Fermionic` / `Bosonic`.
- `SpinMagLike` (trait) — `s()`; provided `spin_type`, `squared`, `dim`; supertraits make implementors subspace elements.
- `SpinLike` (trait, `: SpinMagLike`) — adds `m()`; `phase_factor` = `(-1)^(s-m)`.
- `Spin` (struct) — `|s m⟩`; `new`, `zero`.
- `SpinPairMag<S, I>` (struct) — coupled magnitude `(s1, s2) S` without projection.
- `SpinPair<S, I>` (struct) — `|(s1, s2) S M⟩`; `as_spin_pair_mag`. `S`/`I` may be `SpinPairMag`, so trees nest.
- `Multiplet` (trait, `: SpinLike`) — `type Magnitude: SpinMagLike + Eq + Hash`, `magnitude()`; impls `Spin` (`s`), `SpinPair` (`SpinPairMag`), `Angular` (`l`).
- `spin!` (macro, exported) — `spin!(s, m)` → `Spin`, `spin!((a, b), S)` → `SpinPairMag`, `spin!((a, b), S, M)` → `SpinPair`.
- `get_spin_basis(s)` / `get_spin_basis_iter(s)` (fns) — `|s m⟩`, `m` ascending.
- `get_summed_spin_basis(s1, s2)` (fn) — `|S M⟩` for all allowed `S`, `S` then `M` ascending (used by `coupling`).
- `coupled_spin_range(s1, s2)` (private fn) — `S` in `|s1-s2|..=s1+s2`; shared by the coupled-basis builders.
- `get_spin_pair_magnitudes(s1s, s2s)` (fn) — all `(s1, s2) S`; order `s1`, then `s2`, then ascending `S`.
- `get_spin_pair_basis(mags)` (fn) — expands each `SpinPairMag` into `SpinPair`s, `M` ascending.

### `src/angular.rs`
- `Angular` (struct) — orbital/rotational `|l m⟩` with integer values; `new(u32, i32)`, `l_value`, `m_value`; `From<Spin>` (SPIN-1).
- `angular_range(l_max)` (fn) — `Angular(l, 0)` for `l = 0..=l_max`, partial-wave list (`m` is a placeholder).

### `src/coupling.rs` (feature `faer`)
- `coupling(space, pair: FactorId<InnerState>, first, second) -> FactorTransform<SpinPair<A::Magnitude, B::Magnitude>>` — sparse CG transform (`FactorTransform::sparse`) of a basis factor of `|j1 m1⟩|j2 m2⟩` to `|(j1 j2) J M⟩`; groups uncoupled states by `(j1, j2, M)`; order: `(j1, j2)` by first appearance, `J`, `M` ascending; only `M` present; an incomplete `(j1, j2, M)` group panics in the orthonormality check. Tests: two spins ½ (explicit `U`, `s·i` diagonal), fixed `M`, nested `(f1 f2) F` with `s1·i1` through all levels, incomplete basis.

### `src/ops.rs`
Matrix-element functions on `Braket`s returning `f64` (`0.0` for forbidden transitions); module
doc states notation and conventions, formulas cite VMK.
- `s_squared`, `proj_z`, `ladder_plus`, `ladder_minus`, `dot` (uncoupled `S₁·S₂`) — elementary operators.
- `clebsch_gordan_coef(s1, s2, s3)` — `⟨s1 m1; s2 m2 | s3 m3⟩`.
- `triangle_condition(s1, s2, s3)` — triangle inequality plus integer-sum check.
- `wigner_eckart_factor(braket, k_q)` — `(-1)^(s'-m') (s' k s; -m' q m)`.
- `red_first_subsystem_mel_factor` / `red_second_subsystem_mel_factor` — 6j recoupling for a rank-`k` operator on one spin of a pair.
- `wigner_eckart_dot_product_factor` / `red_dot_product_factor` — `T^k(1)·U^k(2)` in a coupled pair (full / reduced).
- `red_tensor_product_factor(braket, k1, k2, k)` — 9j factor for `[T^k1 ⊗ U^k2]^k`.
- `dot_product_separation` / `tensor_product_separation` — `T·U` / `[T⊗U]^k_q` in an uncoupled basis from per-spin closures of `q`.
- `red_id_mel`, `red_spin_mel`, `red_harmonics_mel`, `red_reduced_harmonics_mel` — reduced elements `⟨‖·‖⟩`.

## Conventions and invariants

- Spins are stored doubled (`HalfU32`/`HalfI32`); phases use `double_value() / 2`, which assumes
  an integer sum (true for triangle-satisfying arguments, silently truncated otherwise).
- Wigner–Eckart convention (Edmonds): `⟨s'm'|T^k_q|s m⟩ = (-1)^(s'-m') (s' k s; -m' q m)
  ⟨s'‖T^k‖s⟩`; all `red_*` functions follow it.
- Coupling order is `|(s1 s2) S⟩`, first pair element first; swapping `pair.0`/`pair.1` changes
  recoupling signs.
- Typical use (`atomic_systems`): `wigner_eckart_factor(f, k_q) * red_*_subsystem_mel_factor(
  f.map(as_spin_pair_mag), k) * red_spin_mel(s)` inside `operator_mel!`.
- `Angular` assumes integer `l`, `m`; only `From<Spin>` checks it.
- `ops.rs` tests check each factor against elementary uncoupled/Clebsch–Gordan references.
