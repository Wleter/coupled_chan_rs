//! Imbeddings of the log-derivative steps for constant and linear references.
//!
//! A step `dr` of the reference equation `psi'' = -W psi` maps the log-derivative `y` to
//!
//! ```text
//! y_new = y4 - y23² / (y + y1),    psi = y23 / (y + y1) psi_new.
//! ```
//!
//! The imbeddings `y1`, `y23` and `y4` are all `1/dr + O(dr W)`, so the terms `1/dr` cancel in
//! `y_new`, which loses `~ε / dr` to rounding in each step. [`ReducedImbeddings`] holds them
//! without `1/dr`, and [`ReducedImbeddings::step`] evaluates the same map with the `1/dr`
//! cancelled analytically. [`get_imbeddings`] gives the full imbeddings of a linear reference in
//! Airy functions, and [`reference_nodes`] the nodes of the reference solution within a step.

use cc_math_utils::airy::eval_airy;
use std::f64::consts::{
    PI,
    TAU,
};

/// The imbeddings `y1`, `y23` and `y4` of a step `dr`, each less `1/dr`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReducedImbeddings {
    pub y1: f64,
    pub y23: f64,
    pub y4: f64,
}

/// Result of [`ReducedImbeddings::step`].
pub(crate) struct ImbeddingStep {
    /// Log-derivative at the end of the step.
    pub log_deriv: f64,
    /// Connection `C` with `psi(start) = C psi(end)`.
    pub connection: f64,
    /// Whether the step adds a node to those of the reference solution (see [`reference_nodes`]).
    pub node: bool,
}

impl ReducedImbeddings {
    /// Returns the imbeddings of the constant reference `w_ref`.
    pub fn constant(w_ref: f64, dr: f64) -> Self {
        if is_short(w_ref, 0., dr) {
            return Self::from_series(w_ref, 0., dr);
        }

        let k = w_ref.abs().sqrt();
        let (y14, y23) = if w_ref < 0. {
            (k / f64::tanh(k * dr), k / f64::sinh(k * dr))
        } else {
            (k / f64::tan(k * dr), k / f64::sin(k * dr))
        };

        Self {
            y1: y14 - 1. / dr,
            y23: y23 - 1. / dr,
            y4: y14 - 1. / dr,
        }
    }

    /// Returns the imbeddings of the linear reference `w_ref + w_deriv_ref (r - r_mid)`, with
    /// `r_mid` the middle of the step.
    pub fn linear(w_ref: f64, w_deriv_ref: f64, dr: f64) -> Self {
        if is_short(w_ref, w_deriv_ref, dr) {
            return Self::from_series(w_ref, w_deriv_ref, dr);
        }

        let imbeddings = get_imbeddings(w_ref, w_deriv_ref, dr);

        Self {
            y1: imbeddings.y1 - 1. / dr,
            y23: imbeddings.y23 - 1. / dr,
            y4: imbeddings.y4 - 1. / dr,
        }
    }

    /// As [`Self::linear`], from the power series in `dr` of the solutions with
    /// `(psi, psi') = (1, 0)` and `(0, 1)` at the start of the step. With `c` and `s` their values
    /// at its end, `y1 = c / s`, `y23 = 1 / s` and `y4 = s' / s`.
    fn from_series(w_ref: f64, w_deriv_ref: f64, dr: f64) -> Self {
        let (c, _) = series_remainders(1., 0., w_ref, w_deriv_ref, dr);
        // of `s / dr`
        let (s, s_deriv) = series_remainders(0., 1., w_ref, w_deriv_ref, dr);
        let scale = 1. / (dr * (1. + s));

        Self {
            y1: (c - s) * scale,
            y23: -s * scale,
            y4: (s_deriv - s) * scale,
        }
    }

    /// Returns the factor `f = 1 + dr b` and the shift `g = d - 2 b - dr b²` of the step
    ///
    /// ```text
    /// y_new = g + f s f,    s = (1 + dr (y + a))^-1 (y + a),    psi = (1 + dr (y + a))^-1 f psi_new,
    /// ```
    ///
    /// with `a`, `b`, `d` the reduced `y1`, `y23`, `y4`. It holds also for a matrix `y`, with
    /// diagonal `a`, `f` and `g`.
    pub fn factor_and_shift(&self, dr: f64) -> (f64, f64) {
        let factor = 1. + dr * self.y23;

        (factor, self.y4 - self.y23 * (1. + factor))
    }

    /// Propagates the log-derivative `y` over the step `dr` (see [`Self::factor_and_shift`]).
    ///
    /// `s` is evaluated as `1 / (1 / (y + a) + dr)`, which holds also for an infinite `y`, at a
    /// zero of `psi`.
    pub fn step(&self, y: f64, dr: f64) -> ImbeddingStep {
        let y_shifted = y + self.y1;
        let (factor, shift) = self.factor_and_shift(dr);

        // 1 / (y + y1) with the full `y1`
        let inversion_term = dr / (1. + dr * y_shifted);
        let s = 1. / (1. / y_shifted + dr);

        ImbeddingStep {
            log_deriv: shift + factor * factor * s,
            connection: factor / (1. + dr * y_shifted),
            node: if dr > 0. { inversion_term < 0. } else { inversion_term >= 0. },
        }
    }
}

/// Returns whether `|W| dr² < 1` within the step.
///
/// For such steps the series of [`series_remainders`] converges quickly. For longer ones the
/// imbeddings are evaluated in closed form, where subtracting `1/dr` costs at most `~ε sqrt|W|`.
fn is_short(w_ref: f64, w_deriv_ref: f64, dr: f64) -> bool {
    (w_ref.abs() + (w_deriv_ref * dr).abs() / 2.) * dr * dr < 1.
}

/// Solves `psi'' = -(w_ref + w_deriv_ref (r - r_mid)) psi` over the step `dr` by the power series
/// `psi = sum_n c_n t^n` in `t = (r - r_start) / dr`.
///
/// Returns `psi` and `dpsi/dt` at `t = 1` without the contributions of `c_0` and `c_1`; they are
/// `O(W dr²)` and accurate relative to their own size.
fn series_remainders(c_0: f64, c_1: f64, w_ref: f64, w_deriv_ref: f64, dr: f64) -> (f64, f64) {
    const N_MAX: usize = 40;

    // d²psi/dt² = -(p + q t) psi
    let p = (w_ref - w_deriv_ref * dr / 2.) * dr * dr;
    let q = w_deriv_ref * dr * dr * dr;

    // c_(n-3), c_(n-2), c_(n-1)
    let mut c = [0., c_0, c_1];
    let (mut value, mut derivative) = (0., 0.);
    for n in 2..=N_MAX {
        let n = n as f64;
        let c_n = -(p * c[1] + q * c[0]) / (n * (n - 1.));
        value += c_n;
        derivative += n * c_n;

        c = [c[1], c[2], c_n];
        if c.iter().map(|c| c.abs()).sum::<f64>() <= 0.01 * f64::EPSILON * value.abs() {
            break;
        }
    }

    (value, derivative)
}

// Log-derivative imbedding airy-function approximation based on:
// A renormalized potential-following propagation algorithm for solving the coupled-
// channels equations. doi: 10.1063/1.4891809, Appendix A2 equations.

struct Imbeddings {
    pub y1: f64,
    pub y23: f64,
    pub y4: f64,
}

const AIRY_ACC: f64 = 1e-20;
const AIRY_N_MAX: usize = 100;
/// Smallest `|x|` at both ends of a step with the asymptotic branch of [`get_imbeddings`].
const ASYMPTOTIC_CRITERION: f64 = 20.0;
/// Largest `|dx| / min(|x|, |x + dx|)` with the asymptotic branch of [`get_imbeddings`].
const ASYMPTOTIC_MAX_RATIO: f64 = 0.25;

fn get_imbeddings(w_ref: f64, mut w_deriv_ref: f64, dr: f64) -> Imbeddings {
    // for stability, todo! reconsider value to be on dimensionless quantity
    if w_deriv_ref == 0.0 {
        w_deriv_ref = 1e-30
    }

    let alpha = -f64::cbrt(w_deriv_ref);
    let rho = -dr / 2.0;
    let beta = w_ref / w_deriv_ref;
    let x = alpha * (rho + beta);
    let dx = alpha * dr;

    // `airy_x(x, dx)` and `airy_y(x, dx)` expand in `1 / zeta` at both ends and in powers of
    // `dx / x`, `airy_y(x + dx, -dx)` in powers of `dx / (x + dx)`. They avoid the cancellation
    // `~ε |x / dx|` of the general branches, which is negligible for long steps. A ratio below 1
    // also keeps both ends on the same side of the turning point.
    let x_min = x.abs().min((x + dx).abs());
    if x_min >= ASYMPTOTIC_CRITERION && dx.abs() <= ASYMPTOTIC_MAX_RATIO * x_min {
        let c2_w = airy_x(x, dx, AIRY_N_MAX, AIRY_ACC);

        let c1_w_neg = airy_y(x, dx, AIRY_N_MAX, AIRY_ACC);
        let c4_w_neg = airy_y(x + dx, -dx, AIRY_N_MAX, AIRY_ACC);

        let w = alpha / PI;

        Imbeddings {
            y1: -alpha * c1_w_neg.0 / c2_w.0 * f64::exp(c1_w_neg.1 - c2_w.1),
            y23: w / c2_w.0 * f64::exp(-c2_w.1),
            y4: -alpha * c4_w_neg.0 / c2_w.0 * f64::exp(c4_w_neg.1 - c2_w.1),
        }
    } else {
        let y = x + dx;

        let airy_x = eval_airy(x);
        let airy_y = eval_airy(y);

        let zeta1 = airy_x.exponent();
        let (m1, theta1) = airy_x.red_moduli_phase();
        let (n1, phi1) = airy_x.red_moduli_phase_deriv();
        let zeta2 = airy_y.exponent();
        let (m2, theta2) = airy_y.red_moduli_phase();
        let (n2, phi2) = airy_y.red_moduli_phase_deriv();

        if x >= 0. && y >= 0. {
            let d = f64::sinh(theta1 - theta2) + f64::tanh(zeta2 - zeta1) * f64::sinh(theta1 + theta2);

            Imbeddings {
                y1: alpha * n1 / m1 * (f64::sinh(theta2 - phi1) - f64::tanh(zeta2 - zeta1) * f64::sinh(theta2 + phi1)) / d,
                y23: alpha / (PI * m1 * m2 * f64::cosh(zeta2 - zeta1) * d),
                y4: alpha * n2 / m2 * (f64::sinh(theta1 - phi2) + f64::tanh(zeta2 - zeta1) * f64::sinh(theta1 + phi2)) / d,
            }
        } else if x < 0. && y < 0. {
            Imbeddings {
                y1: alpha * n1 / m1 * f64::sin(phi1 - theta2) / f64::sin(theta2 - theta1),
                y23: alpha / (PI * m1 * m2 * f64::sin(theta2 - theta1)),
                y4: alpha * n2 / m2 * f64::sin(phi2 - theta1) / f64::sin(theta2 - theta1),
            }
        } else if x >= 0. {
            let d = f64::cosh(theta1)
                * (-f64::cos(theta2) * (1.0 + f64::tanh(zeta1))
                    + f64::tanh(theta1) * f64::sin(theta2) * (1.0 - f64::tanh(zeta1)));

            Imbeddings {
                y1: alpha * n1 / m1
                    * f64::cosh(phi1)
                    * (f64::cos(theta2) * (1.0 + f64::tanh(zeta1))
                        - f64::tanh(phi1) * f64::sin(theta2) * (1.0 - f64::tanh(zeta1)))
                    / d,
                y23: alpha / (PI * m1 * m2 * f64::cosh(zeta1) * d),
                y4: alpha * n2 / m2
                    * f64::cosh(theta1)
                    * (-f64::cos(phi2) * (1.0 + f64::tanh(zeta1))
                        + f64::tanh(theta1) * f64::sin(phi2) * (1.0 - f64::tanh(zeta1)))
                    / d,
            }
        } else {
            let d = f64::cosh(theta2)
                * (f64::cos(theta1) * (1.0 + f64::tanh(zeta2))
                    - f64::tanh(theta2) * f64::sin(theta1) * (1.0 - f64::tanh(zeta2)));

            Imbeddings {
                y1: alpha * n1 / m1
                    * f64::cosh(theta2)
                    * (-f64::cos(phi1) * (1.0 + f64::tanh(zeta2))
                        + f64::tanh(theta2) * f64::sin(phi1) * (1.0 - f64::tanh(zeta2)))
                    / d,
                y23: alpha / (PI * m1 * m2 * f64::cosh(zeta2) * d),
                y4: alpha * n2 / m2
                    * f64::cosh(phi2)
                    * (f64::cos(theta1) * (1.0 + f64::tanh(zeta2))
                        - f64::tanh(phi2) * f64::sin(theta1) * (1.0 - f64::tanh(zeta2)))
                    / d,
            }
        }
    }
}

/// Returns the number of zeros within the step `dr` of the reference solution that vanishes at its
/// start, for the linear reference `w_ref + w_deriv_ref (r - r_mid)` and its imbedding `y23`.
///
/// The propagated solution has this many nodes in the step, plus one if `y + y1 < 0` (`>= 0` for
/// inward steps). The number is nonzero only for steps longer than half a local wavelength.
///
/// It is `floor(phase / PI)` for the phase accumulated over the step. `y23 dr` changes sign at
/// each zero, which gives the parity of the number. The WKB phase `∫ sqrt(W) dr` over the
/// classically allowed part of the step then only has to select among numbers of that parity; it
/// differs from the phase of the Airy functions by at most `PI / 4`, also across a turning point.
pub(crate) fn reference_nodes(w_ref: f64, w_deriv_ref: f64, dr: f64, y23: f64) -> u64 {
    let w_change = w_deriv_ref.abs() * dr.abs() / 2.;
    let w_max = w_ref + w_change;
    let w_min = w_ref - w_change;

    let phase = if w_max <= 0. {
        0.
    } else if w_min > 0. {
        let (k_max, k_min) = (w_max.sqrt(), w_min.sqrt());

        2. / 3. * dr.abs() * (w_max + k_max * k_min + w_min) / (k_max + k_min)
    } else {
        let allowed = dr.abs() * w_max / (w_max - w_min);

        2. / 3. * allowed * w_max.sqrt()
    };

    let parity = if y23 * dr < 0. { 1. } else { 0. };
    let pairs = ((phase / PI - 0.5 - parity) / 2.).round().max(0.);

    (parity + 2. * pairs) as u64
}

/// Calculates X = [Ai(x)*Bi(x+delta)-Ai(x+delta)*BI(x)] using asymptotic expansion in x,
/// assumes |x| >> 1 and  |delta / x| << 1
/// returns pair (A, B) of result A * exp(B).
fn airy_x(x: f64, delta: f64, n_max: usize, acc: f64) -> (f64, f64) {
    if x > 0.0 {
        let delta_x = delta / x;
        let zeta = 2. / 3. * x.sqrt() * x;
        let pow_series_1_4 = power_expansion_at_one(delta_x, 0.25, n_max, acc);
        let pow_series_3_2 = power_expansion_at_one(delta_x, 1.5, n_max, acc);
        let zeta_shifted = zeta * (1. + pow_series_3_2);

        let pre_factor = 1. / (TAU * x.sqrt() * (1. + pow_series_1_4));
        let exp = pow_series_3_2 * zeta;

        let series_1 = airy_power_series(-zeta, n_max, acc);
        let series_1_shifted = airy_power_series(zeta_shifted, n_max, acc);

        let exp_vanishing = f64::exp(-2. * exp.abs());
        let series_2 = airy_power_series(zeta, n_max, acc);
        let series_2_shifted = airy_power_series(-zeta_shifted, n_max, acc);

        if exp > 0. {
            let a = pre_factor * (series_1 * series_1_shifted - exp_vanishing * series_2 * series_2_shifted);
            (a, exp)
        } else {
            let a = pre_factor * (exp_vanishing * series_1 * series_1_shifted - series_2 * series_2_shifted);
            (a, -exp)
        }
    } else {
        let delta_x = delta / x;
        let zeta = 2. / 3. * (-x).sqrt() * (-x);
        let pow_series_1_4 = power_expansion_at_one(delta_x, 0.25, n_max, acc);
        let pow_series_3_2 = power_expansion_at_one(delta_x, 1.5, n_max, acc);
        let zeta_shifted = zeta * (1. + pow_series_3_2);

        let pre_factor = 1. / (PI * (-x).sqrt() * (1. + pow_series_1_4));
        let i_exp = pow_series_3_2 * zeta;

        let sin = f64::sin(i_exp);
        let cos = f64::cos(i_exp);
        let series_odd_shifted = airy_power_series_odd(zeta_shifted, n_max, acc);
        let series_odd = airy_power_series_odd(zeta, n_max, acc);
        let series_even_shifted = airy_power_series_even(zeta_shifted, n_max, acc);
        let series_even = airy_power_series_even(zeta, n_max, acc);

        let a = pre_factor
            * (-sin * (series_odd_shifted * series_odd + series_even * series_even_shifted)
                + cos * (series_odd_shifted * series_even - series_odd * series_even_shifted));

        (a, 0.0)
    }
}

/// Calculates Y = [Ai'(x)*Bi(x+delta)-Ai(x+delta)*BI'(x)] using asymptotic expansion in x,
/// assumes |x| >> 1 and  |delta / x| << 1
/// returns pair of (A, B) of result A * exp(B).
fn airy_y(x: f64, delta: f64, n_max: usize, acc: f64) -> (f64, f64) {
    if x > 0.0 {
        let delta_x = delta / x;
        let zeta = 2. / 3. * x.sqrt().powi(3);
        let pow_series_1_4 = power_expansion_at_one(delta_x, 0.25, n_max, acc);
        let pow_series_3_2 = power_expansion_at_one(delta_x, 1.5, n_max, acc);
        let zeta_shifted = zeta * (1. + pow_series_3_2);

        let pre_factor = -1.0 / (TAU * (1. + pow_series_1_4));
        let exp = pow_series_3_2 * zeta;

        let series_1 = airy_deriv_power_series(-zeta, n_max, acc);
        let series_1_shifted = airy_power_series(zeta_shifted, n_max, acc);

        let exp_vanishing = f64::exp(-2. * exp.abs());
        let series_2 = airy_deriv_power_series(zeta, n_max, acc);
        let series_2_shifted = airy_power_series(-zeta_shifted, n_max, acc);

        if exp > 0. {
            let a = pre_factor * (series_1 * series_1_shifted + exp_vanishing * series_2 * series_2_shifted);
            (a, exp)
        } else {
            let a = pre_factor * (exp_vanishing * series_1 * series_1_shifted + series_2 * series_2_shifted);
            (a, -exp)
        }
    } else {
        let delta_x = delta / x;
        let zeta = 2. / 3. * (-x).sqrt().powi(3);
        let pow_series_1_4 = power_expansion_at_one(delta_x, 0.25, n_max, acc);
        let pow_series_3_2 = power_expansion_at_one(delta_x, 1.5, n_max, acc);
        let zeta_shifted = zeta * (1. + pow_series_3_2);

        let pre_factor = -1. / (PI * (1. + pow_series_1_4));
        let i_exp = pow_series_3_2 * zeta;

        let sin = f64::sin(i_exp);
        let cos = f64::cos(i_exp);
        let series_odd_shifted = airy_power_series_odd(zeta_shifted, n_max, acc);
        let series_odd = airy_deriv_power_series_odd(zeta, n_max, acc);
        let series_even_shifted = airy_power_series_even(zeta_shifted, n_max, acc);
        let series_even = airy_deriv_power_series_even(zeta, n_max, acc);

        let a = pre_factor
            * (cos * (series_odd_shifted * series_odd + series_even * series_even_shifted)
                + sin * (series_odd_shifted * series_even - series_odd * series_even_shifted));

        (a, 0.0)
    }
}

/// Returns the sum of `terms` before the first one at most `acc` times the first term in
/// magnitude.
///
/// The sum is compensated (Neumaier), so its rounding error stays at about one unit in the last
/// place without storing the terms.
///
/// # Panics
///
/// Panics if no term is that small, which includes NaN terms. The series are used only where
/// they converge within their number of terms (see [`get_imbeddings`]), so this is a broken
/// invariant.
fn sum_series(mut terms: impl Iterator<Item = f64>, acc: f64) -> f64 {
    let first = terms.next().expect("a series has at least one term");
    let threshold = acc * first.abs();

    let (mut sum, mut compensation) = (first, 0.);
    let mut last = first;
    for term in terms {
        if term.abs() <= threshold {
            return sum + compensation;
        }

        let new_sum = sum + term;
        compensation += if sum.abs() >= term.abs() {
            (sum - new_sum) + term
        } else {
            (term - new_sum) + sum
        };
        sum = new_sum;
        last = term;
    }

    panic!("series not converged: last term {last:e}, first {first:e}, relative accuracy {acc:e}")
}

/// calculates (1 + x)^k - 1 as a power series with up to `n_max` terms to numerical accuracy `acc`
/// relative to its first term `k x`
fn power_expansion_at_one(x: f64, k: f64, n_max: usize, acc: f64) -> f64 {
    let mut series_n = 1.0;

    let terms = (1..=n_max).map(|n| {
        let n_f = n as f64;
        series_n *= (k + 1. - n_f) / n_f * x;

        series_n
    });

    sum_series(terms, acc)
}

/// Terms `(k, c_k zeta^-k)`, `k = 0, 1, ...`, of the asymptotic expansion of the Airy functions,
/// with `c_0 = 1` and `c_k = c_(k-1) (6k - 5) (6k - 3) (6k - 1) / (216 (2k - 1) k)` (`u_k` of
/// DLMF 9.7.2).
fn airy_terms(zeta: f64) -> impl Iterator<Item = (usize, f64)> {
    let mut term = 1.;

    (0..).map(move |k| {
        if k > 0 {
            let k_f = k as f64;
            term *= 3. / 4. * (6. - 5. / k_f) * ((6. * k_f - 1.) / 54.);
            term /= zeta;
        }

        (k, term)
    })
}

/// Term `(k, d_k zeta^-k)` of the expansion of the Airy derivatives from `(k, c_k zeta^-k)`, with
/// `d_k = -(6k + 1) / (6k - 1) c_k` (`v_k` of DLMF 9.7.2).
fn airy_deriv_term((k, term): (usize, f64)) -> (usize, f64) {
    let k_f = k as f64;

    (k, (1. + 6. * k_f) / (1. - 6. * k_f) * term)
}

/// Terms `(-1)^n t_(2n + parity)` of the terms `(k, t_k)`, for the odd (`parity = 1`) or the even
/// (`parity = 0`) part of an expansion.
fn alternating_part(terms: impl Iterator<Item = (usize, f64)>, parity: usize) -> impl Iterator<Item = f64> {
    terms
        .filter(move |(k, _)| k % 2 == parity)
        .map(|(k, term)| if (k / 2) % 2 == 0 { term } else { -term })
}

/// calculates power series of the airy expansion sum_k c_k zeta^-k, with up to `n_max + 1` terms
/// to numerical accuracy `acc`.
fn airy_power_series(zeta: f64, n_max: usize, acc: f64) -> f64 {
    sum_series(airy_terms(zeta).map(|(_, term)| term).take(n_max + 1), acc)
}

/// calculates power series of the airy derivative expansion sum_k d_k zeta^-k, with up to
/// `n_max + 1` terms to numerical accuracy `acc`.
fn airy_deriv_power_series(zeta: f64, n_max: usize, acc: f64) -> f64 {
    let terms = airy_terms(zeta).map(airy_deriv_term);

    sum_series(terms.map(|(_, term)| term).take(n_max + 1), acc)
}

/// calculates power series of the airy expansion sum_k (-1)^k c_(2k+1) zeta^-(2k+1), with up to
/// `n_max + 1` terms to numerical accuracy `acc` relative to its first term.
fn airy_power_series_odd(zeta: f64, n_max: usize, acc: f64) -> f64 {
    sum_series(alternating_part(airy_terms(zeta), 1).take(n_max + 1), acc)
}

/// calculates power series of the airy derivative expansion sum_k (-1)^k d_(2k+1) zeta^-(2k+1),
/// with up to `n_max + 1` terms to numerical accuracy `acc` relative to its first term.
fn airy_deriv_power_series_odd(zeta: f64, n_max: usize, acc: f64) -> f64 {
    let terms = airy_terms(zeta).map(airy_deriv_term);

    sum_series(alternating_part(terms, 1).take(n_max + 1), acc)
}

/// calculates power series of the airy expansion sum_k (-1)^k c_2k zeta^-2k, with up to
/// `n_max + 1` terms to numerical accuracy `acc`.
fn airy_power_series_even(zeta: f64, n_max: usize, acc: f64) -> f64 {
    sum_series(alternating_part(airy_terms(zeta), 0).take(n_max + 1), acc)
}

/// calculates power series of the airy derivative expansion sum_k (-1)^k d_2k zeta^-2k, with up to
/// `n_max + 1` terms to numerical accuracy `acc`.
fn airy_deriv_power_series_even(zeta: f64, n_max: usize, acc: f64) -> f64 {
    let terms = airy_terms(zeta).map(airy_deriv_term);

    sum_series(alternating_part(terms, 0).take(n_max + 1), acc)
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;

    #[test]
    pub fn test_airy_x() {
        let x = 1000.;
        let delta = 0.1;
        let airy_x_1 = airy_x(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_x_1.0 * f64::exp(airy_x_1.1), 0.118693, 1e-3);

        let x = 100.;
        let delta = -0.1;
        let airy_x_1 = airy_x(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_x_1.0 * f64::exp(airy_x_1.1), -0.0374049, 1e-3);

        let x = -200.;
        let delta = -0.05;
        let airy_x_1 = airy_x(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_x_1.0 * f64::exp(airy_x_1.1), -0.0146218, 1e-3);

        let x = -2000.;
        let delta = 0.2;
        let airy_x_1 = airy_x(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_x_1.0 * f64::exp(airy_x_1.1), 0.00329146, 1e-3);
    }

    #[test]
    pub fn test_airy_y() {
        let x = 1000.;
        let delta = 0.1;
        let airy_y_1 = airy_y(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_y_1.0 * f64::exp(airy_y_1.1), -3.76690, 1e-6);

        let x = 100.;
        let delta = -0.1;
        let airy_y_1 = airy_y(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_y_1.0 * f64::exp(airy_y_1.1), -0.491242, 1e-3);

        let x = -200.;
        let delta = -0.05;
        let airy_y_1 = airy_y(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_y_1.0 * f64::exp(airy_y_1.1), -0.241987, 1e-3);

        let x = -2000.;
        let delta = 0.2;
        let airy_y_1 = airy_y(x, delta, 100, 1e-6);
        assert_approx_eq!(airy_y_1.0 * f64::exp(airy_y_1.1), 0.282239, 1e-3);
    }

    /// The sum stops before the first term at most the accuracy times the first term, also when
    /// that is the last term available; a vanishing first term sums to zero.
    #[test]
    fn test_sum_series() {
        let halves = |n: i32, first: f64| (0..n).map(move |i| first * (-0.5_f64).powi(i));

        assert_eq!(sum_series(halves(10, 1.), 0.2), 0.75);
        assert_eq!(sum_series(halves(4, 1.), 0.2), 0.75);
        assert_eq!(sum_series(halves(10, -8.), 0.2), -6.);
        assert_eq!(sum_series([0., 0.].into_iter(), 0.2), 0.);
    }

    /// Without a term below the accuracy the series did not converge.
    ///
    /// Regression: convergence was read off the number of terms, which was off by one for the
    /// series with a zeroth term, so running out of terms gave no warning.
    #[test]
    #[should_panic(expected = "series not converged")]
    fn test_sum_series_not_converged() {
        sum_series((0..3).map(|i| (-0.5_f64).powi(i)), 0.2);
    }

    /// NaN terms never converge.
    #[test]
    #[should_panic(expected = "series not converged")]
    fn test_sum_series_nan() {
        sum_series([1., f64::NAN, f64::NAN].into_iter(), 0.2);
    }

    /// The compensated sum is exact where a plain sum of the terms in order loses the small ones.
    #[test]
    fn test_sum_series_compensated() {
        let terms = [1., 1e-16, 1e-16, 1e-16, 1e-16, 0.];

        assert_eq!(sum_series(terms.into_iter(), 1e-20), 1. + 4e-16);
    }

    /// The series of the asymptotic branch of [`get_imbeddings`] converge within `AIRY_N_MAX`
    /// terms at the edge of the branch, the nearest end at `ASYMPTOTIC_CRITERION` from the turning
    /// point and the longest step, on both sides of the turning point and in both directions.
    #[test]
    fn test_asymptotic_series_converge_at_edge() {
        let near = ASYMPTOTIC_CRITERION;
        let far = near * (1. + ASYMPTOTIC_MAX_RATIO);

        for (x, dx) in [(near, far - near), (far, near - far), (-near, near - far), (-far, far - near)] {
            let values = [
                airy_x(x, dx, AIRY_N_MAX, AIRY_ACC),
                airy_y(x, dx, AIRY_N_MAX, AIRY_ACC),
                airy_y(x + dx, -dx, AIRY_N_MAX, AIRY_ACC),
            ];

            for (a, b) in values {
                assert!(a.is_finite() && b.is_finite(), "x = {x}, dx = {dx}");
            }
        }
    }

    /// For a constant reference, `k cot(k dr) - 1/dr = -w dr / 3 - w² dr³ / 45 - ...` and
    /// `k / sin(k dr) - 1/dr = w dr / 6 + 7 w² dr³ / 360 + ...`, `w = k²` of either sign. The
    /// imbeddings keep their relative accuracy for steps at which `1/dr` would hide them.
    #[test]
    fn test_constant_short_steps() {
        for w in [2., -2., 0.] {
            for dr in [1e-3_f64, -1e-3, 1e-6, -1e-6] {
                let expected_14 = -w * dr / 3. - w * w * dr.powi(3) / 45.;
                let expected_23 = w * dr / 6. + 7. / 360. * w * w * dr.powi(3);

                for imbeddings in [ReducedImbeddings::constant(w, dr), ReducedImbeddings::linear(w, 0., dr)] {
                    assert_approx_eq!(imbeddings.y1, expected_14, 1e-11, "w = {w}, dr = {dr}");
                    assert_approx_eq!(imbeddings.y23, expected_23, 1e-11, "w = {w}, dr = {dr}");
                    assert_approx_eq!(imbeddings.y4, expected_14, 1e-11, "w = {w}, dr = {dr}");
                }
            }
        }
    }

    /// The series agrees with the closed forms up to the switch at `|W| dr² = 1`.
    #[test]
    fn test_series_against_closed_form() {
        for w_dr_2 in [0.3, 0.999, -0.3, -0.999] {
            for dr in [0.5, -0.5] {
                let w: f64 = w_dr_2 / (dr * dr);
                let k = w.abs().sqrt();
                let (y14, y23) = if w > 0. {
                    (k / (k * dr).tan(), k / (k * dr).sin())
                } else {
                    (k / (k * dr).tanh(), k / (k * dr).sinh())
                };
                let series = ReducedImbeddings::from_series(w, 0., dr);

                assert_approx_eq!(series.y1, y14 - 1. / dr, 1e-13, "w = {w}, dr = {dr}");
                assert_approx_eq!(series.y23, y23 - 1. / dr, 1e-13, "w = {w}, dr = {dr}");
                assert_approx_eq!(series.y4, y14 - 1. / dr, 1e-13, "w = {w}, dr = {dr}");
            }
        }

        // (w_ref, w_deriv_ref) with `|W| dr²` up to 1 for `dr = 0.5`, including turning points
        for (w, w_deriv) in [(0.5, 10.), (0., 15.9), (0., -15.9), (-2., 7.), (3., -3.)] {
            for dr in [0.5, -0.5] {
                let series = ReducedImbeddings::from_series(w, w_deriv, dr);
                let airy = get_imbeddings(w, w_deriv, dr);

                let label = format!("w = {w}, w_deriv = {w_deriv}, dr = {dr}");
                assert_approx_eq!(series.y1 + 1. / dr, airy.y1, 1e-13, "{label}");
                assert_approx_eq!(series.y23 + 1. / dr, airy.y23, 1e-13, "{label}");
                assert_approx_eq!(series.y4 + 1. / dr, airy.y4, 1e-13, "{label}");
            }
        }
    }

    /// Starting at a zero of `psi`, where `y` is infinite, gives `k cot(k dr)` for a constant
    /// reference; a step ending at a zero gives an infinite `y`.
    #[test]
    fn test_step_infinite_log_deriv() {
        for dr in [0.1, -0.1] {
            let imbeddings = ReducedImbeddings::constant(4., dr);
            let step = imbeddings.step(f64::INFINITY, dr);
            assert_approx_eq!(step.log_deriv, 2. / f64::tan(2. * dr), 1e-14, "dr = {dr}");
            assert_eq!(step.connection, 0., "dr = {dr}");

            // free motion with `W = 0`: `psi = 1 - r / dr` vanishes at the end
            let free = ReducedImbeddings::constant(0., dr);
            assert!(free.step(-1. / dr, dr).log_deriv.is_infinite(), "dr = {dr}");
        }
    }
}
