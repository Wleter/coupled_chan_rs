//! Matrix elements of spin operators and angular-momentum recoupling factors.
//!
//! # Conventions
//!
//! - `(a b c; d e f)` is a 3j symbol, `{a b c; d e f}` a 6j symbol, `{a b c; d e f; g h i}` a 9j
//!   symbol (rows separated by `;`), and `<j1 m1 j2 m2|J M>` a Clebsch–Gordan coefficient.
//! - Primed quantum numbers belong to the bra, unprimed ones to the ket.
//! - `|(s1 s2) S M>` is the state of spins `s1` and `s2` coupled, in this order, to `S` with
//!   projection `M`.
//! - `T^k(1)` and `U^k(2)` are rank-`k` tensor operators acting on the first and second spin.
//! - Reduced matrix elements are defined by the Wigner–Eckart theorem:
//!
//!   ```text
//!   <s' m'|T^k_q|s m> = (-1)^(s' - m') (s' k s; -m' q m) <s'||T^k||s>
//!   ```
//!
//! - Scalar product: `T^k · U^k = sum_q (-1)^q T^k_q U^k_-q`.
//! - Tensor product: `[T^k1 ⊗ U^k2]^k_q = sum_(q1, q2) <k1 q1 k2 q2|k q> T^k1_q1 U^k2_q2`.
//!
//! # References
//!
//! VMK: D. A. Varshalovich, A. N. Moskalev, V. K. Khersonskii, *Quantum Theory of Angular
//! Momentum* (World Scientific, 1988).

use std::f64::consts::PI;

use crate::*;

/// Returns `<s' m'|S^2|s m> = s(s + 1) δ(s', s) δ(m', m)`.
#[inline]
pub fn s_squared(spin: Braket<impl SpinMagLike>) -> f64 {
    if spin.bra == spin.ket { spin.bra.squared() } else { 0.0 }
}

/// Returns `<s' m'|S_z|s m> = m δ(s', s) δ(m', m)`.
#[inline]
pub fn proj_z(spin: Braket<impl SpinLike>) -> f64 {
    if spin.bra == spin.ket { spin.bra.m().value() } else { 0.0 }
}

/// Returns `<s' m'|S_+|s m> = sqrt(s(s + 1) - m(m + 1)) δ(s', s) δ(m', m + 1)`.
#[inline]
pub fn ladder_plus(spin: Braket<impl SpinLike>) -> f64 {
    if spin.bra.s() == spin.ket.s() && spin.bra.m().double_value() == spin.ket.m().double_value() + 2 {
        (spin.ket.s().value() * (spin.ket.s().value() + 1.) - spin.bra.m().value() * spin.ket.m().value()).sqrt()
    } else {
        0.0
    }
}

/// Returns `<s' m'|S_-|s m> = sqrt(s(s + 1) - m(m - 1)) δ(s', s) δ(m', m - 1)`.
#[inline]
pub fn ladder_minus(spin: Braket<impl SpinLike>) -> f64 {
    if spin.bra.s() == spin.ket.s() && spin.bra.m().double_value() + 2 == spin.ket.m().double_value() {
        (spin.ket.s().value() * (spin.ket.s().value() + 1.) - spin.bra.m().value() * spin.ket.m().value()).sqrt()
    } else {
        0.0
    }
}

/// Returns `<s1' m1'; s2' m2'|S1 · S2|s1 m1; s2 m2>`.
///
/// Uses `S1 · S2 = S1z S2z + (S1+ S2- + S1- S2+) / 2`.
#[inline]
pub fn dot(spin1: Braket<impl SpinLike>, spin2: Braket<impl SpinLike>) -> f64 {
    let val1 = proj_z(spin1) * proj_z(spin2);
    let val2 = 0.5 * ladder_plus(spin1) * ladder_minus(spin2);
    let val3 = 0.5 * ladder_minus(spin1) * ladder_plus(spin2);

    val1 + val2 + val3
}

/// Returns the Clebsch–Gordan coefficient `<s1 m1 s2 m2|s3 m3>`.
#[inline]
pub fn clebsch_gordan_coef(s1: impl SpinLike, s2: impl SpinLike, s3: impl SpinLike) -> f64 {
    clebsch_gordan::clebsch_gordan(s1.s(), s1.m(), s2.s(), s2.m(), s3.s(), s3.m())
}

/// Returns whether `s1`, `s2` and `s3` satisfy triangle condition.
///
/// True if `|s1 - s2| <= s3 <= s1 + s2` and `s1 + s2 + s3` is an integer.
pub fn triangle_condition(s1: impl SpinMagLike, s2: impl SpinMagLike, s3: impl SpinMagLike) -> bool {
    let ds1 = s1.s().double_value();
    let ds2 = s2.s().double_value();
    let ds3 = s3.s().double_value();

    (ds3 <= ds1 + ds2) && (ds1 <= ds2 + ds3) && (ds2 <= ds3 + ds1) && (ds1 + ds2 + ds3).is_multiple_of(2)
}

/// Returns the Wigner–Eckart factor `(-1)^(s' - m') (s' k s; -m' q m)`.
///
/// Multiplied by the reduced matrix element `<s'||T^k||s>`, it gives `<s' m'|T^k_q|s m>`. `k_q`
/// holds the rank `k` and component `q`.
///
/// Reference: VMK Table 11.14.
#[inline]
pub fn wigner_eckart_factor(s: Braket<impl SpinLike>, k_q: impl SpinLike) -> f64 {
    s.bra.phase_factor() * wigner_3j(s.bra.s(), k_q.s(), s.ket.s(), -s.bra.m(), k_q.m(), s.ket.m())
}

/// Returns the recoupling factor for a rank-`k` operator acting on the first spin of a pair.
///
/// ```text
/// <(s1' s2') S'||T^k(1)||(s1 s2) S>
///     = δ(s2', s2) (-1)^(s1' + s2 + S + k) sqrt((2S + 1)(2S' + 1))
///       * {S' k S; s1 s2 s1'} <s1'||T^k||s1>
/// ```
///
/// Returns everything except `<s1'||T^k||s1>`.
///
/// Reference: VMK Table 11.14.
pub fn red_first_subsystem_mel_factor(
    s: Braket<SpinPairMag<impl SpinMagLike, impl SpinMagLike>>,
    k: impl SpinMagLike,
) -> f64 {
    let s_bra_1 = s.bra.pair.1.s();
    let s_ket_1 = s.ket.pair.1.s();
    if s_bra_1 == s_ket_1 {
        let k = k.s();
        let s_bra_0 = s.bra.pair.0.s();
        let s_ket_0 = s.ket.pair.0.s();
        let s_bra = s.bra.summed;
        let s_ket = s.ket.summed;

        let phase = (-1.0f64).powi((s_bra_0 + s_bra_1 + s_ket + k).double_value() as i32 / 2);
        let factor = red_id_mel(s_bra) * red_id_mel(s_ket);
        let wigner = wigner_6j(s_bra, k, s_ket, s_ket_0, s_ket_1, s_bra_0);

        phase * factor * wigner
    } else {
        0.
    }
}

/// Returns the recoupling factor for a rank-`k` operator acting on the second spin of a pair.
///
/// ```text
/// <(s1' s2') S'||T^k(2)||(s1 s2) S>
///     = δ(s1', s1) (-1)^(s1 + s2 + S' + k) sqrt((2S + 1)(2S' + 1))
///       * {S' k S; s2 s1 s2'} <s2'||T^k||s2>
/// ```
///
/// Returns everything except `<s2'||T^k||s2>`.
///
/// Reference: VMK Table 11.14.
pub fn red_second_subsystem_mel_factor(
    s: Braket<SpinPairMag<impl SpinMagLike, impl SpinMagLike>>,
    k: impl SpinMagLike,
) -> f64 {
    let s_bra_0 = s.bra.pair.0.s();
    let s_ket_0 = s.ket.pair.0.s();

    if s_bra_0 == s_ket_0 {
        let k = k.s();
        let s_bra_1 = s.bra.pair.1.s();
        let s_ket_1 = s.ket.pair.1.s();
        let s_bra = s.bra.summed;
        let s_ket = s.ket.summed;

        let phase = (-1.0f64).powi((s_ket_0 + s_ket_1 + s_bra + k).double_value() as i32 / 2);
        let factor = red_id_mel(s_bra) * red_id_mel(s_ket);
        let wigner = wigner_6j(s_bra, k, s_ket, s_ket_1, s_ket_0, s_bra_1);

        phase * factor * wigner
    } else {
        0.
    }
}

/// Returns the factor of a scalar product of operators on the two spins of a pair.
///
/// ```text
/// <(s1' s2') S' M'|T^k(1) · U^k(2)|(s1 s2) S M>
///     = δ(S', S) δ(M', M) (-1)^(s1 + s2' + S) {s1' S s2'; s2 k s1}
///       * <s1'||T^k||s1> <s2'||U^k||s2>
/// ```
///
/// Returns everything except the two reduced matrix elements. If the spins carry further quantum
/// numbers `γ`, the product of reduced matrix elements becomes a sum over intermediate states,
/// `sum_γ'' <γ' s1'||T^k||γ'' s1> <γ'' s2'||U^k||γ s2>`.
///
/// Reference: VMK Table 11.14.
pub fn wigner_eckart_dot_product_factor(
    s: Braket<SpinPair<impl SpinMagLike, impl SpinMagLike>>,
    k: impl SpinMagLike,
) -> f64 {
    if s.bra.spin == s.ket.spin {
        let k = k.s();
        let s_bra_0 = s.bra.pair.0.s();
        let s_ket_0 = s.ket.pair.0.s();
        let s_bra_1 = s.bra.pair.1.s();
        let s_ket_1 = s.ket.pair.1.s();
        let s = s.bra.s();

        let phase = (-1.0f64).powi((s_ket_0 + s_bra_1 + s).double_value() as i32 / 2);
        let wigner = wigner_6j(s_bra_0, s, s_bra_1, s_ket_1, k, s_ket_0);

        phase * wigner
    } else {
        0.
    }
}

/// Returns the reduced form of [`wigner_eckart_dot_product_factor`].
///
/// ```text
/// <(s1' s2') S'||T^k(1) · U^k(2)||(s1 s2) S>
///     = δ(S', S) (-1)^(s1 + s2' + S) sqrt(2S + 1) {s1' S s2'; s2 k s1}
///       * <s1'||T^k||s1> <s2'||U^k||s2>
/// ```
///
/// Returns everything except the two reduced matrix elements.
///
/// Reference: VMK Table 11.14.
pub fn red_dot_product_factor(s: Braket<SpinPairMag<impl SpinMagLike, impl SpinMagLike>>, k: impl SpinMagLike) -> f64 {
    if s.bra.s() == s.ket.s() {
        let k = k.s();
        let s_bra_0 = s.bra.pair.0.s();
        let s_ket_0 = s.ket.pair.0.s();
        let s_bra_1 = s.bra.pair.1.s();
        let s_ket_1 = s.ket.pair.1.s();
        let s = s.bra.s();

        let phase = (-1.0f64).powi((s_ket_0 + s_bra_1 + s).double_value() as i32 / 2);
        let wigner = wigner_6j(s_bra_0, s, s_bra_1, s_ket_1, k, s_ket_0);

        phase * wigner * red_id_mel(s)
    } else {
        0.
    }
}

/// Returns the recoupling factor of a tensor product of operators on the two spins of a pair.
///
/// ```text
/// <(s1' s2') S'||[T^k1(1) ⊗ U^k2(2)]^k||(s1 s2) S>
///     = sqrt((2S + 1)(2S' + 1)(2k + 1)) {s1' s1 k1; s2' s2 k2; S' S k}
///       * <s1'||T^k1||s1> <s2'||U^k2||s2>
/// ```
///
/// Returns everything except the two reduced matrix elements.
///
/// Reference: VMK Table 11.14.
pub fn red_tensor_product_factor(
    s: Braket<SpinPairMag<impl SpinMagLike, impl SpinMagLike>>,
    k1: impl SpinMagLike,
    k2: impl SpinMagLike,
    k: impl SpinMagLike,
) -> f64 {
    let k1 = k1.s();
    let k2 = k2.s();
    let k = k.s();
    let s_bra_1 = s.bra.pair.0.s();
    let s_ket_1 = s.ket.pair.0.s();
    let s_bra_2 = s.bra.pair.1.s();
    let s_ket_2 = s.ket.pair.1.s();
    let s_bra = s.bra.s();
    let s_ket = s.ket.s();

    let factor = red_id_mel(k) * red_id_mel(s_bra) * red_id_mel(s_ket);
    let wigner = wigner_9j([s_bra_1, s_ket_1, k1], [s_bra_2, s_ket_2, k2], [s_bra, s_ket, k]);

    factor * wigner
}

/// Returns a scalar product of operators on two spins from their single-spin matrix elements.
///
/// ```text
/// <s1' m1'; s2' m2'|T^k(1) · U^k(2)|s1 m1; s2 m2>
///     = sum_q (-1)^q <s1' m1'|T^k_q|s1 m1> <s2' m2'|U^k_-q|s2 m2>
/// ```
///
/// `t1_mel(q)` and `t2_mel(q)` return `<s1' m1'|T^k_q|s1 m1>` and `<s2' m2'|U^k_q|s2 m2>`. Only
/// `q = m1' - m1` contributes; the result is zero unless it is a component of rank `k` and
/// `m2' - m2 = -q`.
pub fn dot_product_separation(
    s1: Braket<impl SpinLike>,
    s2: Braket<impl SpinLike>,
    k: impl SpinMagLike,
    t1_mel: impl Fn(HalfI32) -> f64,
    t2_mel: impl Fn(HalfI32) -> f64,
) -> f64 {
    let q1 = s1.bra.m() - s1.ket.m();
    let q2 = s2.bra.m() - s2.ket.m();

    if q1 == -q2 && is_tensor_component(k, q1) {
        (-1f64).powi(q1.double_value() / 2) * t1_mel(q1) * t2_mel(q2)
    } else {
        0.0
    }
}

/// Returns a tensor product of operators on two spins from their single-spin matrix elements.
///
/// ```text
/// <s1' m1'; s2' m2'|[T^k1(1) ⊗ U^k2(2)]^k_q|s1 m1; s2 m2>
///     = sum_(q1, q2) <k1 q1 k2 q2|k q> <s1' m1'|T^k1_q1|s1 m1> <s2' m2'|U^k2_q2|s2 m2>
/// ```
///
/// `kq` holds `k` and `q`. `t1_mel(q1)` and `t2_mel(q2)` return `<s1' m1'|T^k1_q1|s1 m1>` and
/// `<s2' m2'|U^k2_q2|s2 m2>`. Only `q1 = m1' - m1` and `q2 = m2' - m2` contribute; the result is
/// zero unless they are components of ranks `k1` and `k2` with `q1 + q2 = q`.
pub fn tensor_product_separation(
    s1: Braket<impl SpinLike>,
    s2: Braket<impl SpinLike>,
    k1: impl SpinMagLike,
    k2: impl SpinMagLike,
    kq: impl SpinLike,
    t1_mel: impl Fn(HalfI32) -> f64,
    t2_mel: impl Fn(HalfI32) -> f64,
) -> f64 {
    let q1 = s1.bra.m() - s1.ket.m();
    let q2 = s2.bra.m() - s2.ket.m();

    if q1 + q2 == kq.m() && is_tensor_component(k1, q1) && is_tensor_component(k2, q2) {
        clebsch_gordan::clebsch_gordan(k1.s(), q1, k2.s(), q2, kq.s(), kq.m()) * t1_mel(q1) * t2_mel(q2)
    } else {
        0.0
    }
}

/// Returns whether `q` is a component of a rank-`k` tensor: `|q| <= k` and `k - q` is an integer.
fn is_tensor_component(k: impl SpinMagLike, q: HalfI32) -> bool {
    let dk = k.s().double_value();
    let dq = q.double_value().unsigned_abs();

    dq <= dk && (dk + dq).is_multiple_of(2)
}

/// Returns the reduced matrix element of the identity, `<s||1||s> = sqrt(2s + 1)`.
///
/// Reference: VMK Eq. 13.2.2. (9).
#[inline]
pub fn red_id_mel(s: impl SpinMagLike) -> f64 {
    f64::sqrt(s.dim() as f64)
}

/// Returns the reduced matrix element of the spin operator, `<s||S||s> = sqrt(s(s + 1)(2s + 1))`.
///
/// Reference: VMK Eq. 13.2.7. (95).
#[inline]
pub fn red_spin_mel(s: impl SpinMagLike) -> f64 {
    let s = s.s().value();

    (s * (2. * s + 1.) * (s + 1.)).sqrt()
}

/// Returns the reduced matrix element of a spherical harmonic, `<l'||Y^k||l>`, with `k = l_sph`.
///
/// ```text
/// <l'||Y^k||l> = (-1)^l' sqrt((2l' + 1)(2k + 1)(2l + 1) / (4π)) (l' k l; 0 0 0)
/// ```
///
/// Reference: VMK Eq. 13.2.8. (105).
#[inline]
pub fn red_harmonics_mel(l: Braket<impl SpinMagLike>, l_sph: impl SpinMagLike) -> f64 {
    let l_sph = l_sph.s();
    let l_bra = l.bra.s();
    let l_ket = l.ket.s();

    (-1f64).powi(l_bra.double_value() as i32 / 2)
        * f64::sqrt((l_sph.dim() * l_bra.dim() * l_ket.dim()) as f64 / (4. * PI))
        * wigner_3j(l_bra, l_sph, l_ket, hi32!(0), hi32!(0), hi32!(0))
}

/// Returns the reduced matrix element of a Racah-normalised spherical harmonic,
/// `<l'||C^k||l>`, with `k = l_sph`.
///
/// ```text
/// <l'||C^k||l> = (-1)^l' sqrt((2l' + 1)(2l + 1)) (l' k l; 0 0 0),
/// C^k_q = sqrt(4π / (2k + 1)) Y^k_q
/// ```
///
/// Reference: VMK Eq. 13.2.8. (107).
#[inline]
pub fn red_reduced_harmonics_mel(l: Braket<impl SpinMagLike>, l_sph: impl SpinMagLike) -> f64 {
    let l_sph = l_sph.s();
    let l_bra = l.bra.s();
    let l_ket = l.ket.s();

    (-1f64).powi(l_bra.double_value() as i32 / 2)
        * f64::sqrt((l_ket.dim() * l_bra.dim()) as f64)
        * wigner_3j(l_bra, l_sph, l_ket, hi32!(0), hi32!(0), hi32!(0))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use cc_math_utils::assert_approx_eq;
    use clebsch_gordan::{
        hi32,
        hu32,
    };
    use hilbert_space::operator::{
        Braket,
        kron_delta,
    };

    use super::*;
    use crate::Spin;
    use crate::angular::Angular;

    fn rank_1_components() -> [HalfI32; 3] {
        [hi32!(-1), hi32!(0), hi32!(1)]
    }

    /// Returns `<s' m'|S_q|s m>` for the spherical components `S_0 = S_z`, `S_±1 = ∓S_± / sqrt(2)`.
    fn spin_component(spin: Braket<Spin>, q: HalfI32) -> f64 {
        match q.double_value() {
            0 => proj_z(spin),
            2 => -ladder_plus(spin) / SQRT_2,
            -2 => ladder_minus(spin) / SQRT_2,
            _ => panic!("rank 1 has no component q = {q}"),
        }
    }

    /// Returns `<s1' m1'; s2' m2'|[S1 ⊗ S2]^k_q|s1 m1; s2 m2>` from the definition of the tensor
    /// product.
    fn spin_tensor_product(spin1: Braket<Spin>, spin2: Braket<Spin>, kq: Spin) -> f64 {
        rank_1_components()
            .iter()
            .flat_map(|&q1| rank_1_components().map(|q2| (q1, q2)))
            .map(|(q1, q2)| {
                clebsch_gordan(hu32!(1), q1, hu32!(1), q2, kq.s, kq.m)
                    * spin_component(spin1, q1)
                    * spin_component(spin2, q2)
            })
            .sum()
    }

    /// Returns the matrix element between coupled states `|(s1 s2) S M>` of an operator given by
    /// its matrix elements `uncoupled_mel(spin1, spin2)` in the uncoupled basis `|s1 m1; s2 m2>`.
    fn coupled_mel(
        braket: Braket<SpinPair<HalfU32, HalfU32>>,
        uncoupled_mel: impl Fn(Braket<Spin>, Braket<Spin>) -> f64,
    ) -> f64 {
        let components = |state: SpinPair<HalfU32, HalfU32>| {
            get_spin_basis_iter(state.pair.0).filter_map(move |spin1| {
                let spin2 = Spin::new(state.pair.1, state.m() - spin1.m);

                (spin2.m.double_value().unsigned_abs() <= spin2.s.double_value())
                    .then(|| (spin1, spin2, clebsch_gordan_coef(spin1, spin2, state.spin)))
            })
        };
        let uncoupled_mel = &uncoupled_mel;

        components(braket.bra)
            .flat_map(|(bra1, bra2, cg_bra)| {
                components(braket.ket).map(move |(ket1, ket2, cg_ket)| {
                    cg_bra * cg_ket * uncoupled_mel(Braket::new(bra1, ket1), Braket::new(bra2, ket2))
                })
            })
            .sum()
    }

    fn single_spin_basis() -> Vec<Spin> {
        [hu32!(1 / 2), hu32!(1), hu32!(3 / 2)]
            .into_iter()
            .flat_map(get_spin_basis_iter)
            .collect()
    }

    fn spin_pair_basis() -> Vec<SpinPair<HalfU32, HalfU32>> {
        get_spin_pair_basis(get_spin_pair_magnitudes(
            [hu32!(1 / 2), hu32!(1), hu32!(3 / 2)],
            [hu32!(1 / 2), hu32!(1)],
        ))
    }

    fn brakets<T: Copy>(basis: &[T]) -> impl Iterator<Item = Braket<T>> {
        basis
            .iter()
            .flat_map(|&bra| basis.iter().map(move |&ket| Braket::new(bra, ket)))
    }

    #[test]
    fn test_spin_operators() {
        let s1 = Spin::new(hu32!(7 / 2), hi32!(3 / 2));
        let s2 = Spin::new(hu32!(7 / 2), hi32!(5 / 2));
        let s3 = Spin::new(hu32!(5 / 2), hi32!(3 / 2));
        let s4 = Spin::new(hu32!(6), hi32!(4));

        assert_eq!(s_squared(Braket::new(s1, s1)), 63. / 4.);
        assert_eq!(s_squared(Braket::new(s1, s2)), 0.);
        assert_eq!(s_squared(Braket::new(s1, s3)), 0.);

        let mel = proj_z(Braket::new(s1, s1));
        assert_eq!(mel, 1.5);

        let mel = proj_z(Braket::new(s1, s2));
        assert_eq!(mel, 0.);

        let mel = proj_z(Braket::new(s1, s3));
        assert_eq!(mel, 0.);

        let mel = ladder_plus(Braket::new(s2, s1));
        assert_approx_eq!(mel, f64::sqrt(48.) / 2., 1e-14);

        let mel = ladder_plus(Braket::new(s1, s2));
        assert_eq!(mel, 0.);

        let mel = ladder_plus(Braket::new(s2, s3));
        assert_eq!(mel, 0.);

        let mel = ladder_minus(Braket::new(s1, s2));
        assert_approx_eq!(mel, f64::sqrt(48.) / 2., 1e-14);

        let mel = ladder_minus(Braket::new(s2, s1));
        assert_eq!(mel, 0.);

        let mel = ladder_minus(Braket::new(s3, s2));
        assert_eq!(mel, 0.);

        let mel = clebsch_gordan_coef(s1, s2, s4);
        assert_approx_eq!(mel, -f64::sqrt(7. / 11.) / 2., 1e-14);

        let mel = clebsch_gordan_coef(s2, s3, s4);
        assert_approx_eq!(mel, f64::sqrt(35. / 66.), 1e-14);
    }

    #[test]
    fn test_triangle_condition() {
        assert!(triangle_condition(hu32!(1), hu32!(1), hu32!(2)));
        assert!(triangle_condition(hu32!(1), hu32!(1), hu32!(0)));
        assert!(triangle_condition(hu32!(1 / 2), hu32!(1 / 2), hu32!(1)));
        assert!(triangle_condition(hu32!(0), hu32!(3 / 2), hu32!(3 / 2)));

        assert!(!triangle_condition(hu32!(1), hu32!(1), hu32!(3)));
        assert!(!triangle_condition(hu32!(3), hu32!(1), hu32!(1)));
        assert!(!triangle_condition(hu32!(1), hu32!(3), hu32!(1)));
        assert!(!triangle_condition(hu32!(1 / 2), hu32!(1), hu32!(1)));
    }

    #[test]
    fn test_wigner_eckart_factor() {
        let basis = single_spin_basis();

        for spin in brakets(&basis) {
            let identity = wigner_eckart_factor(spin, Spin::zero()) * red_id_mel(spin.ket);
            assert_approx_eq!(identity, kron_delta([spin]), 1e-14, "{spin:?}");

            for q in rank_1_components() {
                let mel = wigner_eckart_factor(spin, Spin::new(hu32!(1), q))
                    * kron_delta([spin.map(|s| s.s)])
                    * red_spin_mel(spin.ket);

                assert_approx_eq!(mel, spin_component(spin, q), 1e-14, "{spin:?}, q = {q}");
            }
        }
    }

    #[test]
    fn test_subsystem_mel_factors() {
        let basis = spin_pair_basis();

        for pair in brakets(&basis) {
            let mags = pair.map(|s| s.as_spin_pair_mag());
            let spin1 = pair.map(|s| s.pair.0);
            let spin2 = pair.map(|s| s.pair.1);

            for q in rank_1_components() {
                let we_factor = wigner_eckart_factor(pair, Spin::new(hu32!(1), q));

                let mel = we_factor
                    * red_first_subsystem_mel_factor(mags, hu32!(1))
                    * kron_delta([spin1])
                    * red_spin_mel(spin1.ket);
                let expected = coupled_mel(pair, |s1, s2| spin_component(s1, q) * kron_delta([s2]));
                assert_approx_eq!(mel, expected, 1e-13, "S1, {pair:?}, q = {q}");

                let mel = we_factor
                    * red_second_subsystem_mel_factor(mags, hu32!(1))
                    * kron_delta([spin2])
                    * red_spin_mel(spin2.ket);
                let expected = coupled_mel(pair, |s1, s2| kron_delta([s1]) * spin_component(s2, q));
                assert_approx_eq!(mel, expected, 1e-13, "S2, {pair:?}, q = {q}");
            }
        }
    }

    #[test]
    fn test_dot_product_factors() {
        let basis = spin_pair_basis();

        for pair in brakets(&basis) {
            let mags = pair.map(|s| s.as_spin_pair_mag());
            let spins = pair.map(|s| s.pair);
            let red_mels = red_spin_mel(pair.bra.pair.0) * red_spin_mel(pair.bra.pair.1);
            let expected = coupled_mel(pair, dot);

            let mel = wigner_eckart_dot_product_factor(pair, hu32!(1)) * kron_delta([spins]) * red_mels;
            assert_approx_eq!(mel, expected, 1e-13, "{pair:?}");

            // A scalar operator: `<S M|X|S M> = <S||X||S> / sqrt(2S + 1)`.
            let mel = wigner_eckart_factor(pair, Spin::zero())
                * red_dot_product_factor(mags, hu32!(1))
                * kron_delta([spins])
                * red_mels;
            assert_approx_eq!(mel, expected, 1e-13, "reduced, {pair:?}");

            if pair.bra == pair.ket {
                let (s1, s2, s) = (pair.bra.pair.0, pair.bra.pair.1, pair.bra);
                let closed_form = (s.squared() - s1.squared() - s2.squared()) / 2.;
                assert_approx_eq!(expected, closed_form, 1e-13, "{pair:?}");
            }
        }
    }

    #[test]
    fn test_dot_product_separation() {
        let basis = single_spin_basis();

        for spin1 in brakets(&basis) {
            for spin2 in brakets(&basis) {
                let mel = dot_product_separation(
                    spin1,
                    spin2,
                    hu32!(1),
                    |q| spin_component(spin1, q),
                    |q| spin_component(spin2, q),
                );

                assert_approx_eq!(mel, dot(spin1, spin2), 1e-14, "{spin1:?}, {spin2:?}");
            }
        }
    }

    #[test]
    fn test_tensor_product_separation() {
        let basis = single_spin_basis();

        for spin1 in brakets(&basis) {
            for spin2 in brakets(&basis) {
                // [S1 ⊗ S2]^0_0 = -S1 · S2 / sqrt(3)
                let scalar = spin_tensor_product(spin1, spin2, Spin::zero());
                assert_approx_eq!(scalar, -dot(spin1, spin2) / 3f64.sqrt(), 1e-14, "{spin1:?}, {spin2:?}");

                for kq in [hu32!(0), hu32!(1), hu32!(2)].into_iter().flat_map(get_spin_basis_iter) {
                    let mel = tensor_product_separation(
                        spin1,
                        spin2,
                        hu32!(1),
                        hu32!(1),
                        kq,
                        |q| spin_component(spin1, q),
                        |q| spin_component(spin2, q),
                    );
                    let expected = spin_tensor_product(spin1, spin2, kq);

                    assert_approx_eq!(mel, expected, 1e-14, "{spin1:?}, {spin2:?}, kq = {kq:?}");
                }
            }
        }
    }

    #[test]
    fn test_red_tensor_product_factor() {
        let basis = spin_pair_basis();

        for pair in brakets(&basis) {
            let mags = pair.map(|s| s.as_spin_pair_mag());
            let spins = pair.map(|s| s.pair);
            let red_mels = red_spin_mel(pair.ket.pair.0) * red_spin_mel(pair.ket.pair.1);

            for kq in [hu32!(0), hu32!(1), hu32!(2)].into_iter().flat_map(get_spin_basis_iter) {
                let mel = wigner_eckart_factor(pair, kq)
                    * red_tensor_product_factor(mags, hu32!(1), hu32!(1), kq.s)
                    * kron_delta([spins])
                    * red_mels;
                let expected = coupled_mel(pair, |s1, s2| spin_tensor_product(s1, s2, kq));

                // Elements that vanish by symmetry of the 9j symbol come out as rounding noise on
                // both sides, so compare absolutely; all elements here are of order one.
                assert_approx_eq!(mel - expected, 0., 1e-13, "{pair:?}, kq = {kq:?}");
            }
        }
    }

    #[test]
    fn test_harmonics_mel() {
        // <l' m|cos θ|l m> from (2l + 1) x P_l^m = (l - m + 1) P_(l+1)^m + (l + m) P_(l-1)^m
        // (DLMF 14.10.3) with orthonormal Y_lm:
        // <l+1 m|cos θ|l m> = sqrt(((l + 1)^2 - m^2) / ((2l + 1)(2l + 3))), zero for l' = l.
        let cos_mel = |l: i32, m: i32| f64::sqrt(((l + 1).pow(2) - m.pow(2)) as f64 / ((2 * l + 1) * (2 * l + 3)) as f64);

        for l in 0..=6u32 {
            for m in -(l as i32)..=l as i32 {
                let ket = Angular::new(l, m);
                let cos_theta = |bra: Angular| {
                    let braket = Braket::new(bra, ket);
                    wigner_eckart_factor(braket, Spin::new(hu32!(1), hi32!(0))) * red_reduced_harmonics_mel(braket, hu32!(1))
                };

                assert_approx_eq!(
                    cos_theta(Angular::new(l + 1, m)),
                    cos_mel(l as i32, m),
                    1e-14,
                    "l = {l}, m = {m}"
                );
                assert_eq!(cos_theta(ket), 0., "l = {l}, m = {m}");
                if m.unsigned_abs() < l {
                    // <l-1 m|cos θ|l m> = <l m|cos θ|l-1 m>
                    let expected = cos_mel(l as i32 - 1, m);
                    assert_approx_eq!(cos_theta(Angular::new(l - 1, m)), expected, 1e-14, "l = {l}, m = {m}");
                }
            }
        }

        // Y^k_q = sqrt((2k + 1) / (4π)) C^k_q
        for l_bra in 0..=4u32 {
            for l_ket in 0..=4u32 {
                for k in 0..=4u32 {
                    let l = Braket::new(l_bra, l_ket);
                    let expected = f64::sqrt((2 * k + 1) as f64 / (4. * PI)) * red_reduced_harmonics_mel(l, k);

                    assert_approx_eq!(red_harmonics_mel(l, k), expected, 1e-14, "{l:?}, k = {k}");
                }
            }
        }
    }
}
