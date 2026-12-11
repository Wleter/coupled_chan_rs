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
/// `t1_mel(q)` and `t2_mel(q)` return `<s1' m1'|T^k_q|s1 m1>` and `<s2' m2'|U^k_q|s2 m2>`.
pub fn dot_product_separation(
    s1: Braket<impl SpinLike>,
    s2: Braket<impl SpinLike>,
    k: impl SpinMagLike,
    t1_mel: impl Fn(HalfI32) -> f64,
    t2_mel: impl Fn(HalfI32) -> f64,
) -> f64 {
    let q1 = s1.bra.m() - s1.ket.m();
    let q2 = s2.bra.m() - s2.ket.m();

    if q1 == -q2 && q1.double_value().unsigned_abs() <= k.s().double_value() {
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
/// `<s2' m2'|U^k2_q2|s2 m2>`.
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

    if q1 + q2 == kq.m()
        && q1.double_value().unsigned_abs() <= k1.s().double_value()
        && q2.double_value().unsigned_abs() <= k2.s().double_value()
    {
        clebsch_gordan::clebsch_gordan(k1.s(), q1, k2.s(), q2, kq.s(), kq.m()) * t1_mel(q1) * t2_mel(q2)
    } else {
        0.0
    }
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

    #[test]
    fn test_spin_operators() {
        let s1 = Spin::new(hu32!(7 / 2), hi32!(3 / 2));
        let s2 = Spin::new(hu32!(7 / 2), hi32!(5 / 2));
        let s3 = Spin::new(hu32!(5 / 2), hi32!(3 / 2));
        let s4 = Spin::new(hu32!(6), hi32!(4));

        let mel = proj_z(Braket::new(s1, s1));
        assert_eq!(mel, 1.5);

        let mel = proj_z(Braket::new(s1, s2));
        assert_eq!(mel, 0.);

        let mel = proj_z(Braket::new(s1, s3));
        assert_eq!(mel, 0.);

        let mel = ladder_plus(Braket::new(s2, s1));
        assert_eq!(mel, f64::sqrt(48.) / 2.);

        let mel = ladder_plus(Braket::new(s1, s2));
        assert_eq!(mel, 0.);

        let mel = ladder_plus(Braket::new(s2, s3));
        assert_eq!(mel, 0.);

        let mel = ladder_minus(Braket::new(s1, s2));
        assert_eq!(mel, f64::sqrt(48.) / 2.);

        let mel = ladder_minus(Braket::new(s2, s1));
        assert_eq!(mel, 0.);

        let mel = ladder_minus(Braket::new(s3, s2));
        assert_eq!(mel, 0.);

        let mel = clebsch_gordan_coef(s1, s2, s4);
        assert_eq!(mel, -f64::sqrt(7. / 11.) / 2.);

        let mel = clebsch_gordan_coef(s2, s3, s4);
        assert_eq!(mel, f64::sqrt(35. / 66.));
    }

    #[test]
    fn test_wigner_eckart_operators() {
        let s1 = Spin::new(hu32!(7 / 2), hi32!(3 / 2));
        let s2 = Spin::new(hu32!(7 / 2), hi32!(5 / 2));

        let s_z = wigner_eckart_factor(Braket::new(s1, s1), Spin::new(hu32!(1), hi32!(0))) * red_spin_mel(s1);
        assert_eq!(s_z, s1.m.value());

        let mel = -ladder_plus(Braket::new(s2, s1)) / f64::sqrt(2.);
        let mel_eckart = wigner_eckart_factor(Braket::new(s2, s1), Spin::new(hu32!(1), hi32!(1)))
            * kron_delta([Braket::new(s2.s, s1.s)])
            * red_spin_mel(s2);
        assert_eq!(mel, mel_eckart);

        let s1 = hu32!(1 / 2);
        let s2 = hu32!(1);

        let f1 = SpinPair::new((s1, s2), Spin::new(hu32!(3 / 2), hi32!(1 / 2)));
        let f2 = SpinPair::new((s1, s2), Spin::new(hu32!(3 / 2), hi32!(1 / 2)));
        let braket = Braket::new(f1, f2);

        let mel_eckart_1 = wigner_eckart_factor(braket, Spin::new(hu32!(1), hi32!(0)))
            * red_first_subsystem_mel_factor(braket.map(|x| x.as_spin_pair_mag()), hu32!(1))
            * red_spin_mel(s1);

        let mel: f64 = get_spin_basis(s1)
            .iter()
            .map(|&spin| {
                clebsch_gordan(s1, spin.m, s2, f1.m() - spin.m, f1.s(), f1.m())
                    * clebsch_gordan(s1, spin.m, s2, f1.m() - spin.m, f2.s(), f2.m())
                    * spin.m.value()
            })
            .sum();

        assert_eq!(mel_eckart_1, mel);

        let mel_eckart_2 = wigner_eckart_factor(braket, Spin::new(hu32!(1), hi32!(0)))
            * red_second_subsystem_mel_factor(braket.map(|x| x.as_spin_pair_mag()), hu32!(1))
            * red_spin_mel(s2);

        let mel: f64 = get_spin_basis(s2)
            .iter()
            .map(|&spin| {
                clebsch_gordan(s1, f1.m() - spin.m, s2, spin.m, f1.s(), f1.m())
                    * clebsch_gordan(s1, f1.m() - spin.m, s2, spin.m, f2.s(), f2.m())
                    * spin.m.value()
            })
            .sum();

        assert_eq!(mel_eckart_2, mel);

        assert_eq!(mel_eckart_1 + mel_eckart_2, proj_z(braket))
    }
}
