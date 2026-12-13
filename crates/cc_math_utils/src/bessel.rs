/// Calculates riccati bessel function of the first kind j_n(x)
///
/// "Handbook of Mathematical Functions" - eq. 10.3.2 (written as z j_n(z))
pub fn riccati_j(n: u32, x: f64) -> f64 {
    riccati_j_recurrence_deriv(n, x).0
}

/// Calculates riccati bessel function of the third kind n_n(x) = -y_n(x)
///
/// "Handbook of Mathematical Functions" - eq. 10.3.2 (written as -z y_n(z))
pub fn riccati_n(n: u32, x: f64) -> f64 {
    forwards_bessel_recurrence_deriv(n, x, f64::cos(x), f64::cos(x) / x + f64::sin(x)).0
}

/// Calculates riccati bessel function of the first kind j_n(x)
/// and the corresponding derivative
///
/// "Handbook of Mathematical Functions" - eq. 10.3.2 (written as z j_n(z))
pub fn riccati_j_deriv(n: u32, x: f64) -> (f64, f64) {
    let (value, value_deriv) = riccati_j_recurrence_deriv(n, x);

    (value, value_deriv + value / x)
}

/// Spherical `j_n` part of [`riccati_j_deriv`] in the recurrence's `(value, deriv)` convention.
///
/// For `n <= x` the forward recurrence from `ĵ_0`, `ĵ_1` is used, otherwise the backward (Miller)
/// recurrence normalised to `ĵ_0`:
/// - For `n <= x`, `j_n` and `y_n` both oscillate with comparable amplitude, so the forward
///   recurrence is stable. The backward recurrence is not suitable there: its start order lies only
///   `DELTA` above the turning point, and the `y_n` admixture it starts with is not suppressed
///   enough.
/// - For `n > x`, `j_n` decreases with `n` while `y_n` grows, so the forward recurrence amplifies
///   rounding errors along `y_n`. The backward recurrence, started above `n`, suppresses `y_n`
///   instead.
fn riccati_j_recurrence_deriv(n: u32, x: f64) -> (f64, f64) {
    let (f_0, f_1) = (f64::sin(x), f64::sin(x) / x - f64::cos(x));

    if n as f64 <= x {
        forwards_bessel_recurrence_deriv(n, x, f_0, f_1)
    } else {
        backwards_bessel_recurrence_deriv(n, x, f_0, f_1)
    }
}

/// Calculates riccati bessel function of the third kind n_n(x) = -y_n(x)
/// and the corresponding derivative
///
/// "Handbook of Mathematical Functions" - eq. 10.3.2 (written as -z y_n(z))
pub fn riccati_n_deriv(n: u32, x: f64) -> (f64, f64) {
    let (value, value_deriv) = forwards_bessel_recurrence_deriv(n, x, f64::cos(x), f64::cos(x) / x + f64::sin(x));

    (value, value_deriv + value / x)
}

/// Calculates ratio of the riccati modified spherical bessel function of the first kind
/// (that is $sqrt(x) I_{n+1/2}(x)) at points `x_1`, `x_2`
///
/// "Handbook of Mathematical Functions" - eq. 10.2.2 (written as z * sqrt(pi/2z) I_{n+1/2}(z))
pub fn ratio_riccati_i(n: u32, x_1: f64, x_2: f64) -> f64 {
    let red_i_0 = |x| (1. - f64::exp(-2.0 * x)) / 2.0;
    let red_i_1 = |x| -(1. - f64::exp(-2.0 * x)) / (2.0 * x) + (1. + f64::exp(-2.0 * x)) / 2.0;

    // Calculates riccati I bessel without leading exponent
    let i_1 = backwards_mod_bessel_recurrence(n, x_1, red_i_0(x_1), red_i_1(x_1));
    let i_2 = backwards_mod_bessel_recurrence(n, x_2, red_i_0(x_2), red_i_1(x_2));

    f64::exp(x_1 - x_2) * i_1 / i_2
}

/// Calculates ratio of the riccati modified spherical bessel function of the third kind
/// (that is $sqrt(x) K_{n+1/2}(x)) at points `x_1`, `x_2`
///
/// "Handbook of Mathematical Functions" - eq. 10.2.4 (written as z * sqrt(pi/2z) K_{n+1/2}(z))
pub fn ratio_riccati_k(n: u32, x_1: f64, x_2: f64) -> f64 {
    let red_k_0 = |_| 1.0;
    let red_k_1 = |x| 1.0 + 1.0 / x;

    // Calculates riccati $(-1)^(n+1) * K$ bessel without leading exponent
    let k_1 = forwards_mod_bessel_recurrence(n, x_1, -red_k_0(x_1), red_k_1(x_1));
    let k_2 = forwards_mod_bessel_recurrence(n, x_2, -red_k_0(x_2), red_k_1(x_2));

    f64::exp(x_2 - x_1) * k_1 / k_2
}

/// Calculates the log derivative of riccati modified spherical bessel function of the first kind
/// (that is $sqrt(x) I_{n+1/2}(x))
///
/// "Handbook of Mathematical Functions" - eq. 10.2.2 (written as z * sqrt(pi/2z) I_{n+1/2}(z))
pub fn riccati_i_log_deriv(n: u32, x: f64) -> f64 {
    let red_i_0 = (1. - f64::exp(-2.0 * x)) / 2.0;
    let red_i_1 = -(1. - f64::exp(-2.0 * x)) / (2.0 * x) + (1. + f64::exp(-2.0 * x)) / 2.0;

    let log_deriv = backwards_mod_bessel_recurrence_log_deriv(n, x, red_i_1 / red_i_0);

    log_deriv + 1. / x
}

/// Calculates the log derivative of riccati modified spherical bessel function of the third kind
/// (that is $sqrt(x) K_{n+1/2}(x))
///
/// "Handbook of Mathematical Functions" - eq. 10.2.4 (written as z * sqrt(pi/2z) K_{n+1/2}(z))
pub fn riccati_k_log_deriv(n: u32, x: f64) -> f64 {
    let red_k_0 = 1.0;
    let red_k_1 = 1.0 + 1.0 / x;

    let log_deriv = forwards_mod_bessel_recurrence_log_deriv(n, x, -red_k_1 / red_k_0);

    log_deriv + 1. / x
}

/// Calculates f_n(x) and its derivative (g(x), d Bessel(x)/dx) given n, x, f_0(x), f_1(x)
/// "Handbook of Mathematical Functions" - eq. 10.1.19 using forward method
fn forwards_bessel_recurrence_deriv(n: u32, x: f64, f_0: f64, f_1: f64) -> (f64, f64) {
    if n == 0 {
        return (f_0, -f_1);
    }
    if n == 1 {
        return (f_1, f_0 - (n + 1) as f64 / x * f_1);
    }

    let mut f_k_1 = f_0;
    let mut f_k = f_1;
    let mut f_new;
    for k in 1..n {
        f_new = (2 * k + 1) as f64 / x * f_k - f_k_1;
        f_k_1 = f_k;
        f_k = f_new;
    }

    (f_k, f_k_1 - (n + 1) as f64 / x * f_k)
}

const DELTA: u32 = 30;

/// Calculates f_n(x) and its derivative (g(x), d Bessel(x)/dx) given n, x, f_0(x), f_1(x)
/// "Handbook of Mathematical Functions" - eq. 10.1.19 using backwards method
fn backwards_bessel_recurrence_deriv(n: u32, x: f64, f_0: f64, f_1: f64) -> (f64, f64) {
    if n == 0 {
        return (f_0, -f_1);
    }
    if n == 1 {
        return (f_1, f_0 - (n + 1) as f64 / x * f_1);
    }

    let n_max = n + x.ceil() as u32 + DELTA;

    let mut f_k_1 = 0.;
    let mut f_k = 1.;
    let mut f_new;
    for k in (n..=n_max).rev() {
        f_new = (2 * k + 1) as f64 / x * f_k - f_k_1;
        f_k_1 = f_k;
        f_k = f_new;
    }
    let f_n = f_k_1;
    let f_n_minus_1 = f_k;
    for k in (1..n).rev() {
        f_new = (2 * k + 1) as f64 / x * f_k - f_k_1;
        f_k_1 = f_k;
        f_k = f_new;
    }
    if !f_k.is_finite() {
        return (0., 0.);
    }

    let scale = f_0 / f_k;

    let f_n = f_n * scale;
    let f_n_minus_1 = f_n_minus_1 * scale;

    (f_n, f_n_minus_1 - (n + 1) as f64 / x * f_n)
}

/// Calculates log derivative of f_n(x) given n, x, f_0(x), f_1(x).
/// "Handbook of Mathematical Functions" - eq. 10.2.18 using backwards method
fn backwards_mod_bessel_recurrence_log_deriv(n: u32, x: f64, r_0: f64) -> f64 {
    if n == 0 {
        return r_0;
    }

    let n_max = n + x.ceil() as u32 + DELTA;

    let mut r_k = 0.;
    for k in ((n + 1)..=n_max).rev() {
        r_k = 1. / ((2 * k + 1) as f64 / x + r_k);
    }
    let r_n = r_k;
    for k in (1..=n).rev() {
        r_k = 1. / ((2 * k + 1) as f64 / x + r_k);
    }
    let scale = r_0 / r_k;

    let r_n = r_n * scale;

    n as f64 / x + r_n
}

/// Calculates logarithmic derivative of f_n(x) given n, x, f_0(x), f_1(x).
/// "Handbook of Mathematical Functions" - eq. 10.2.18 using forwards method
fn forwards_mod_bessel_recurrence_log_deriv(n: u32, x: f64, r_0: f64) -> f64 {
    if n == 0 {
        return r_0;
    }

    let mut r_k = r_0;
    for k in 1..=n {
        r_k = 1. / r_k - (2 * k + 1) as f64 / x;
    }

    n as f64 / x + r_k
}

/// Calculates f_n(x) given n, x, f_0(x), f_1(x) using forwards propagation.
/// "Handbook of Mathematical Functions" - eq. 10.2.18
fn forwards_mod_bessel_recurrence(n: u32, x: f64, f_0: f64, f_1: f64) -> f64 {
    if n == 0 {
        return f_0;
    }
    if n == 1 {
        return f_1;
    }

    let mut f_k_1 = f_0;
    let mut f_k = f_1;
    let mut f_new;
    for k in 1..n {
        f_new = f_k_1 - (2 * k + 1) as f64 / x * f_k;
        f_k_1 = f_k;
        f_k = f_new;
    }

    f_k
}

/// Calculates f_n(x) given n, x, f_0(x), f_1(x) using backwards propagation.
/// "Handbook of Mathematical Functions" - eq. 10.2.18
fn backwards_mod_bessel_recurrence(n: u32, x: f64, f_0: f64, f_1: f64) -> f64 {
    if n == 0 {
        return f_0;
    }
    if n == 1 {
        return f_1;
    }
    let n_max = n + x.ceil() as u32 + DELTA;

    let mut f_k_1 = 0.;
    let mut f_k = 1.;
    let mut f_new;
    for k in (n..=n_max).rev() {
        f_new = (2 * k + 1) as f64 / x * f_k + f_k_1;
        f_k_1 = f_k;
        f_k = f_new;
    }
    let f_n = f_k_1;
    for k in (1..n).rev() {
        f_new = (2 * k + 1) as f64 / x * f_k + f_k_1;
        f_k_1 = f_k;
        f_k = f_new;
    }
    let scale = f_0 / f_k;

    f_n * scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assert_approx_eq,
        logspace,
    };

    const ORDERS: [u32; 8] = [0, 1, 2, 3, 5, 10, 20, 50];

    /// A&S 10.1.11-12 (`z j_n`, `-z y_n` for n = 0, 1, 2) and their derivatives.
    #[test]
    fn test_riccati_closed_forms() {
        for x in [1f64, 2.5, 7., 30., 1000.] {
            let (s, c) = x.sin_cos();
            let j = [
                (s, c),
                (s / x - c, c / x - s / (x * x) + s),
                (
                    (3. / (x * x) - 1.) * s - 3. * c / x,
                    -6. * s / (x * x * x) + (3. / (x * x) - 1.) * c + 3. * s / x + 3. * c / (x * x),
                ),
            ];
            let n = [
                (c, -s),
                (c / x + s, -s / x - c / (x * x) + c),
                (
                    (3. / (x * x) - 1.) * c + 3. * s / x,
                    -6. * c / (x * x * x) - (3. / (x * x) - 1.) * s + 3. * c / x - 3. * s / (x * x),
                ),
            ];

            for order in 0..3 {
                let (j_value, j_deriv) = riccati_j_deriv(order, x);
                let (n_value, n_deriv) = riccati_n_deriv(order, x);

                assert_approx_eq!(j_value, j[order as usize].0, 1e-12, "n = {order}, x = {x}");
                assert_approx_eq!(j_deriv, j[order as usize].1, 1e-12, "n = {order}, x = {x}");
                assert_approx_eq!(n_value, n[order as usize].0, 1e-12, "n = {order}, x = {x}");
                assert_approx_eq!(n_deriv, n[order as usize].1, 1e-12, "n = {order}, x = {x}");

                assert_eq!(riccati_j(order, x), j_value);
                assert_eq!(riccati_n(order, x), n_value);
            }
        }
    }

    /// Wronskian `ĵ_n n̂_n' - ĵ_n' n̂_n = -1` (A&S 10.1.6 for `z j_n`, `-z y_n`).
    #[test]
    fn test_riccati_wronskian() {
        for n in ORDERS {
            for x in logspace(-2., 3., 26) {
                let (j, j_deriv) = riccati_j_deriv(n, x);
                let (y, y_deriv) = riccati_n_deriv(n, x);

                assert_approx_eq!(j * y_deriv - j_deriv * y, -1., 1e-10, "n = {n}, x = {x}");
            }
        }
    }

    /// Modified functions for n = 0, 1, 2 (A&S 10.2.12-15, up to normalisation), written with
    /// `e^-x`-scaled `sinh`/`cosh` so that large `x` does not overflow:
    /// `Î_0 = sinh`, `Î_1 = cosh - sinh / x`, `Î_2 = (3/x² + 1) sinh - 3 cosh / x`, and
    /// `K̂_n ∝ e^-x (1, 1 + 1/x, 1 + 3/x + 3/x²)`.
    /// Returns `(e^-x Î_n, e^-x Î_n', e^x K̂_n, e^x K̂_n')` for n = 0, 1, 2.
    fn modified_closed_forms(x: f64) -> [(f64, f64, f64, f64); 3] {
        let sh = (1. - f64::exp(-2. * x)) / 2.;
        let ch = (1. + f64::exp(-2. * x)) / 2.;
        let (x2, x3) = (x * x, x * x * x);

        [
            (sh, ch, 1., -1.),
            (ch - sh / x, sh - ch / x + sh / x2, 1. + 1. / x, -1. - 1. / x - 1. / x2),
            (
                (3. / x2 + 1.) * sh - 3. * ch / x,
                -6. * sh / x3 + (3. / x2 + 1.) * ch - 3. * sh / x + 3. * ch / x2,
                1. + 3. / x + 3. / x2,
                -1. - 3. / x - 6. / x2 - 6. / x3,
            ),
        ]
    }

    #[test]
    fn test_modified_closed_forms() {
        for x in [0.5f64, 1., 5., 20., 100., 700.] {
            let x2 = x + 1.;
            let forms = modified_closed_forms(x);
            let forms_2 = modified_closed_forms(x2);

            for n in 0..3 {
                let (i, i_deriv, k, k_deriv) = forms[n as usize];
                let (i_2, _, k_2, _) = forms_2[n as usize];

                // n = 2 at small x loses ~3 digits to cancellation in the closed form itself
                let tol = if n == 2 && x < 1. { 1e-11 } else { 1e-13 };

                assert_approx_eq!(ratio_riccati_i(n, x, x2), f64::exp(x - x2) * i / i_2, tol, "n = {n}, x = {x}");
                assert_approx_eq!(ratio_riccati_k(n, x, x2), f64::exp(x2 - x) * k / k_2, tol, "n = {n}, x = {x}");
                assert_approx_eq!(riccati_i_log_deriv(n, x), i_deriv / i, tol, "n = {n}, x = {x}");
                assert_approx_eq!(riccati_k_log_deriv(n, x), k_deriv / k, tol, "n = {n}, x = {x}");
            }
        }
    }

    /// The log-derivatives must match the central difference of the logarithm of the ratios,
    /// up to and beyond the argument range where the unscaled functions overflow.
    #[test]
    fn test_modified_log_deriv_vs_ratio() {
        for n in ORDERS {
            for x in [0.1, 1., 10., 100., 800.] {
                let h = 1e-4 * x;

                let i_central = ratio_riccati_i(n, x + h, x - h).ln() / (2. * h);
                let k_central = ratio_riccati_k(n, x + h, x - h).ln() / (2. * h);

                assert_approx_eq!(riccati_i_log_deriv(n, x), i_central, 1e-7, "n = {n}, x = {x}");
                assert_approx_eq!(riccati_k_log_deriv(n, x), k_central, 1e-7, "n = {n}, x = {x}");
            }
        }
    }

    /// Ratios must compose: `R(x1, x2) R(x2, x3) = R(x1, x3)`, also where `e^x` overflows.
    #[test]
    fn test_modified_ratio_composition() {
        for n in ORDERS {
            for (x1, x2, x3) in [(0.5, 1., 3.), (5., 10., 20.), (800., 850., 900.)] {
                let i_composed = ratio_riccati_i(n, x1, x2) * ratio_riccati_i(n, x2, x3);
                let k_composed = ratio_riccati_k(n, x1, x2) * ratio_riccati_k(n, x2, x3);

                assert_approx_eq!(i_composed, ratio_riccati_i(n, x1, x3), 1e-12);
                assert_approx_eq!(k_composed, ratio_riccati_k(n, x1, x3), 1e-12);
            }
        }
    }

    #[test]
    fn test_bessel() {
        assert_approx_eq!(riccati_j_deriv(5, 1e-3).0, 9.62001e-23, 1e-5);
        assert_approx_eq!(riccati_j_deriv(5, 1e-3).1, 5.77201e-19, 1e-5);
        assert_approx_eq!(riccati_j_deriv(50, 1e-2).0, 3.63286e-183, 1e-5);
        assert_approx_eq!(riccati_j_deriv(50, 1e-2).1, 1.85276e-179, 1e-5);

        assert_approx_eq!(riccati_j_deriv(5, 1e1).0, -0.555345, 1e-5);
        assert_approx_eq!(riccati_j_deriv(5, 1e1).1, -0.77822, 1e-5);
        assert_approx_eq!(riccati_j_deriv(50, 1e1).0, 2.2307e-30, 1e-5);
        assert_approx_eq!(riccati_j_deriv(50, 1e1).1, 1.11579e-29, 1e-5);

        assert_approx_eq!(riccati_n_deriv(5, 1e-3).0, 9.45e17, 1e-5);
        assert_approx_eq!(riccati_n_deriv(5, 1e-3).1, -4.725e21, 1e-5);
        assert_approx_eq!(riccati_n_deriv(50, 1e-3).0, 2.72539e228, 1e-5);
        assert_approx_eq!(riccati_n_deriv(50, 1e-3).1, -1.36270e233, 1e-5);

        assert_approx_eq!(riccati_n_deriv(5, 1e1).0, -0.938335, 1e-5);
        assert_approx_eq!(riccati_n_deriv(5, 1e1).1, 0.485767, 1e-5);
        assert_approx_eq!(riccati_n_deriv(50, 1e1).0, 4.52823e28, 1e-5);
        assert_approx_eq!(riccati_n_deriv(50, 1e1).1, -2.21789e29, 1e-5);

        assert_approx_eq!(riccati_i_log_deriv(5, 1e-3), 6000., 1e-5);
        assert_approx_eq!(riccati_i_log_deriv(50, 1e-3), 51000., 1e-5);
        assert_approx_eq!(riccati_i_log_deriv(5, 1e1), 1.1531, 1e-5);
        assert_approx_eq!(riccati_i_log_deriv(50, 1e1), 5.1962056, 1e-5);

        assert_approx_eq!(riccati_k_log_deriv(5, 1e-3), -5000., 1e-5);
        assert_approx_eq!(riccati_k_log_deriv(50, 1e-3), -50000., 1e-5);
        assert_approx_eq!(riccati_k_log_deriv(5, 1e1), -1.12973, 1e-5);
        assert_approx_eq!(riccati_k_log_deriv(50, 1e1), -5.1, 1e-5);

        assert_approx_eq!(ratio_riccati_i(5, 5.0, 10.0), 0.00157309, 1e-5);
        assert_approx_eq!(ratio_riccati_i(10, 5.0, 10.0), 0.00011066, 1e-5);
        assert_approx_eq!(ratio_riccati_k(5, 5.0, 10.0), 487.227, 1e-5);
        assert_approx_eq!(ratio_riccati_k(10, 5.0, 10.0), 5633.13, 1e-5);
    }
}
