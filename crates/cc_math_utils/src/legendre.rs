use std::cmp::Ordering;

/// Returns the legendre polynomials up to order `j` at `x`.
pub fn legendre_polynomials(j: u32, x: f64) -> Vec<f64> {
    let j = j as usize;
    let mut p = vec![0.0; j + 1];

    p[0] = 1.0;
    if j == 0 {
        return p;
    }
    p[1] = x;

    for i in 2..=j {
        p[i] = ((2 * i - 1) as f64 / i as f64) * x * p[i - 1] - ((i - 1) as f64 / i as f64) * p[i - 2];
    }

    p
}

/// Returns the associated legendre polynomials up to order `j` at `x`.
///
/// Entries with `l < |m|` are zero, so the result is all zeros if `|m| > j`.
pub fn associated_legendre_polynomials(j: u32, m: i32, x: f64) -> Vec<f64> {
    let m_u = m.unsigned_abs();
    if m == 0 {
        return legendre_polynomials(j, x);
    }

    let j = j as usize;
    let m_u = m_u as usize;

    let mut p = vec![0.0; j + 1];
    if m_u > j {
        return p;
    }

    p[m_u] = (-1.0f64).powi(m) * double_factorial(2 * m_u as u32 - 1) * (1. - x * x).powf(m_u as f64 / 2.0);
    if m < 0 {
        p[m_u] *= negate_m(m_u as u32, m_u as i32);
    }
    if m_u == j {
        return p;
    }

    p[m_u + 1] = if m < 0 {
        x * p[m_u]
    } else {
        x * (2. * m_u as f64 + 1.) * p[m_u]
    };

    for i in m_u + 2..=j {
        let l = i - 1;

        p[i] = (((2 * l + 1) as f64) * x * p[i - 1] - (l as f64 + m as f64) * p[i - 2]) / (l as f64 - m as f64 + 1.);
    }

    p
}

pub fn double_factorial(n: u32) -> f64 {
    assert!(n < 100, "Double factorial too high n");
    if n == 0 {
        return 1.;
    }

    let mut value = n as f64;
    for k in (2..n - 1).rev().step_by(2) {
        value *= k as f64
    }

    value
}

fn negate_m(l: u32, m: i32) -> f64 {
    assert!(m < 50, "Double factorial too high m");

    match m.cmp(&0) {
        Ordering::Greater => {
            let mut value = (-1.0f64).powi(m);
            let min = l as i32 - m;
            let max = l as i32 + m;

            for k in min..max {
                value /= k as f64 + 1.
            }

            value
        }
        Ordering::Less => {
            let mut value = (-1.0f64).powi(m);
            let min = l as i32 + m;
            let max = l as i32 - m;

            for k in min..max {
                value *= k as f64 + 1.
            }

            value
        }
        Ordering::Equal => 1.0,
    }
}

/// Returns normalization factor of Associated Legendre Polynomial P_l^m.
pub fn normalization(l: u32, m: i32) -> f64 {
    assert!(m < 50, "Double factorial too high m");

    let norm2 = match m.cmp(&0) {
        Ordering::Greater => {
            let mut value = 1.0;
            let min = l as i32 - m;
            let max = l as i32 + m;

            for k in min..max {
                value /= k as f64 + 1.;
            }

            value
        }
        Ordering::Less => {
            let mut value = 1.0;
            let min = l as i32 + m;
            let max = l as i32 - m;

            for k in min..max {
                value *= k as f64 + 1.
            }

            value
        }
        Ordering::Equal => 1.0,
    };

    (norm2 * (l as f64 + 0.5)).sqrt()
}

#[cfg(test)]
mod tests {
    use crate::legendre::{
        associated_legendre_polynomials,
        double_factorial,
        legendre_polynomials,
        normalization,
    };
    use crate::{
        assert_approx_eq,
        linspace,
    };

    #[test]
    fn test_legendre() {
        let legendre = legendre_polynomials(5, 0.3);
        let expected = vec![1.0, 0.3, -0.365, -0.3825, 0.0729375, 0.34538625];
        assert_approx_eq!(iter => legendre, expected, 1e-6);

        let legendre = legendre_polynomials(5, -0.7);
        let expected = vec![1.0, -0.7, 0.235, 0.1925, -0.4120625, 0.36519875];
        assert_approx_eq!(iter => legendre, expected, 1e-6);

        let legendre = associated_legendre_polynomials(5, 3, 0.3);
        let expected = vec![0.0, 0.0, 0.0, -13.02127, -27.3446672, 8.6591446];
        assert_approx_eq!(iter => legendre, expected, 1e-6);

        let legendre = associated_legendre_polynomials(5, 2, -0.7);
        let expected = vec![0.0, 0.0, 1.53, -5.355, 9.29475, -8.808975];
        assert_approx_eq!(iter => legendre, expected, 1e-6);
    }

    /// Closed forms with the Condon–Shortley phase (DLMF 14.5.11, 14.7.10, 14.9.3).
    #[test]
    fn test_legendre_closed_forms() {
        for x in linspace(-1., 1., 21) {
            let s = f64::sqrt(1. - x * x);

            let expected = [1., x, (3. * x * x - 1.) / 2., (5. * x * x * x - 3. * x) / 2.];
            assert_approx_eq!(iter => legendre_polynomials(3, x), expected, 1e-14, "x = {x}");

            let expected = [0., -s, -3. * x * s, -1.5 * (5. * x * x - 1.) * s];
            assert_approx_eq!(iter => associated_legendre_polynomials(3, 1, x), expected, 1e-13, "x = {x}");

            let expected = [0., 0., 3. * s * s, 15. * x * s * s];
            assert_approx_eq!(iter => associated_legendre_polynomials(3, 2, x), expected, 1e-13, "x = {x}");

            let expected = [0., 0., 0., -15. * s * s * s];
            assert_approx_eq!(iter => associated_legendre_polynomials(3, 3, x), expected, 1e-13, "x = {x}");

            // P_l^{-m} = (-1)^m (l - m)! / (l + m)! P_l^m
            let expected = [0., s / 2., x * s / 2., (5. * x * x - 1.) * s / 8.];
            assert_approx_eq!(iter => associated_legendre_polynomials(3, -1, x), expected, 1e-14, "x = {x}");

            let expected = [0., 0., s * s / 8., x * s * s / 8.];
            assert_approx_eq!(iter => associated_legendre_polynomials(3, -2, x), expected, 1e-14, "x = {x}");
        }
    }

    #[test]
    fn test_legendre_edge_orders() {
        assert_eq!(legendre_polynomials(0, 0.3), vec![1.0]);
        assert_eq!(associated_legendre_polynomials(0, 0, 0.3), vec![1.0]);

        for m in [-3, 3] {
            let full = associated_legendre_polynomials(5, m, 0.3);

            assert_eq!(associated_legendre_polynomials(3, m, 0.3), full[..4]);
            assert_eq!(associated_legendre_polynomials(2, m, 0.3), vec![0.0; 3]);
            assert_eq!(associated_legendre_polynomials(0, m, 0.3), vec![0.0]);
        }

        // DLMF 14.7.1: P_l(1) = 1, P_l(-1) = (-1)^l; P_l^m(±1) = 0 for m != 0
        let sign = |l: usize| if l.is_multiple_of(2) { 1. } else { -1. };
        assert_approx_eq!(iter => legendre_polynomials(6, 1.), [1.; 7], 1e-14);
        assert_approx_eq!(iter => legendre_polynomials(6, -1.), (0..7).map(sign).collect::<Vec<_>>(), 1e-14);
        for m in [-2, -1, 1, 2] {
            assert_approx_eq!(iter => associated_legendre_polynomials(6, m, 1.), [0.; 7], 1e-14, "m = {m}");
            assert_approx_eq!(iter => associated_legendre_polynomials(6, m, -1.), [0.; 7], 1e-14, "m = {m}");
        }
    }

    /// `normalization(l, m) P_l^m` must be orthonormal on `[-1, 1]` for fixed `m`. The overlaps
    /// are polynomials, integrated with the composite Simpson rule.
    #[test]
    fn test_normalization() {
        let l_max = 6;
        let intervals = 4000;
        let h = 2. / intervals as f64;

        for m in -3i32..=3 {
            let l_min = m.unsigned_abs() as usize;
            let mut overlaps = [[0.; 7]; 7];

            for i in 0..=intervals {
                let weight = match i {
                    0 => 1.,
                    i if i == intervals => 1.,
                    i if i % 2 == 1 => 4.,
                    _ => 2.,
                } * h
                    / 3.;
                let p = associated_legendre_polynomials(l_max, m, -1. + i as f64 * h);

                for l1 in l_min..=l_max as usize {
                    for l2 in l_min..=l_max as usize {
                        overlaps[l1][l2] +=
                            weight * normalization(l1 as u32, m) * p[l1] * normalization(l2 as u32, m) * p[l2];
                    }
                }
            }

            for (l1, row) in overlaps.iter().enumerate().skip(l_min) {
                for (l2, overlap) in row.iter().enumerate().skip(l_min) {
                    let expected = if l1 == l2 { 1. } else { 0. };

                    assert_approx_eq!(*overlap, expected, 1e-9, "m = {m}, l = {l1}, {l2}");
                }
            }
        }
    }

    #[test]
    fn test_double_factorial() {
        let expected = [1., 1., 2., 3., 8., 15., 48., 105., 384., 945., 3840.];
        for (n, e) in expected.into_iter().enumerate() {
            assert_eq!(double_factorial(n as u32), e);
        }
    }

    #[test]
    #[should_panic(expected = "Double factorial too high n")]
    fn test_double_factorial_too_high() {
        double_factorial(100);
    }
}
