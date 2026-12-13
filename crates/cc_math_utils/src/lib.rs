use std::error::Error;
use std::fmt::Display;

pub mod bessel;
pub mod legendre;

pub mod airy;
#[cfg(feature = "faer")]
pub mod interpolations;

/// Creates evenly spaced grid of points [start, end] (including) with n points.
pub fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }

    let mut result = Vec::with_capacity(n);
    let step = (end - start) / (n as f64 - 1.0);

    for i in 0..n {
        result.push(start + (i as f64) * step);
    }

    result
}

/// Creates logarithmically spaced grid of points [10^start, 10^end] (including) with n points.
pub fn logspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![10.0f64.powf(start)];
    }

    let mut result = Vec::with_capacity(n);
    let step = (end - start) / (n as f64 - 1.0);

    for i in 0..n {
        result.push((10.0f64).powf(start + (i as f64) * step));
    }

    result
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum RootError {
    NoConvergence,
    RootOutside,
}

impl Display for RootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RootError::NoConvergence => writeln!(f, "Root Error: No convergence"),
            RootError::RootOutside => writeln!(f, "Root Error: Root outside of bounds"),
        }
    }
}
impl Error for RootError {}

/// Finds a root of `f` in the bracket given by `lower` and `upper` (`[x, f(x)]` pairs) with
/// Brent's method.
///
/// Returns a bracket end directly if `f` is zero there. Otherwise it stops when the bracket is
/// narrower than `err` or when the next step is smaller than `err`, returning
/// that unevaluated step. The second stop saves evaluations near simple roots, but at a multiple
/// root (where `f` is flat) the result can be much farther than `err` from the root.
///
/// # Errors
///
/// Returns [`RootError::RootOutside`] if `f` has the same sign (or is NaN) at both bracket ends,
/// and [`RootError::NoConvergence`] if neither stop is reached within `max_iter` iterations.
pub fn brent_root_method(
    lower: [f64; 2],
    upper: [f64; 2],
    mut f: impl FnMut(f64) -> f64,
    err: f64,
    max_iter: u32,
) -> Result<f64, RootError> {
    if lower[1] == 0. {
        return Ok(lower[0]);
    }
    if upper[1] == 0. {
        return Ok(upper[0]);
    }
    if lower[1].is_nan() || upper[1].is_nan() || (lower[1] < 0.) == (upper[1] < 0.) {
        return Err(RootError::RootOutside);
    }

    let (mut a, mut ya, mut b, mut yb) = sort_secant(lower[0], lower[1], upper[0], upper[1]);

    let (mut c, mut yc, mut d) = (a, ya, a);
    let mut bisection_last = true;

    for i in 0..max_iter {
        if yb == 0. || (a - b).abs() < err {
            return Ok(b);
        }

        let yab = ya - yb;
        let yac = ya - yc;
        let ybc = yb - yc;

        // written with ratios of function values so that tiny values do not underflow
        let mut s = if (ya != yc) && (yb != yc) {
            a * (yb / yab) * (yc / yac) - b * (ya / yab) * (yc / ybc) + c * (ya / yac) * (yb / ybc)
        } else {
            b + (b - a) * (yb / yab)
        };

        let cond1 = (s - b) * (s - (3. * a + b) / 4.) > 0.;
        let cond2 = bisection_last && (s - b).abs() >= (b - c).abs() / 2.;
        let cond3 = !bisection_last && (s - b).abs() >= (c - d).abs() / 2.;
        let cond4 = bisection_last && (b - c).abs() < err;
        let cond5 = !bisection_last && (c - d).abs() < err;

        if cond1 || cond2 || cond3 || cond4 || cond5 {
            s = (a + b) / 2.;
            bisection_last = true;
        } else {
            bisection_last = false;
        }

        // Second stop, as in MOLSCAT: a step below `err` counts as convergence. Near a simple root
        // the interpolation approaches from one side and the far bracket end barely moves, so the
        // bracket stop above would take several more evaluations to trigger. At a multiple root
        // small steps occur far from the root, so this stop is inaccurate there.
        if (s - b).abs() < err && i != 0 {
            return Ok(s);
        }

        let ys = f(s);
        d = c;
        c = b;
        yc = yb;
        // signs are compared directly because the product `ya * ys` can underflow to zero
        if (ya < 0.) != (ys < 0.) {
            (a, ya, b, yb) = sort_secant(a, ya, s, ys)
        } else {
            (a, ya, b, yb) = sort_secant(s, ys, b, yb)
        }
    }

    Err(RootError::NoConvergence)
}

fn sort_secant(a: f64, ya: f64, b: f64, yb: f64) -> (f64, f64, f64, f64) {
    if ya.abs() > yb.abs() { (a, ya, b, yb) } else { (b, yb, a, ya) }
}

/// Asserts that two `f64` values are approximately equal in the sense of [`approx_eq!`].
///
/// Like [`assert_eq!`], it accepts an optional message with format arguments, which is only
/// evaluated on failure.
///
/// # Syntax
///
/// - `assert_approx_eq!(x, y, err)` for single element
/// - `assert_approx_eq!(x, y, err, "format {}", args)` with a custom message
/// - `assert_approx_eq!(iter => x, y, err)` for all elements of slices, arrays or vectors
/// - `assert_approx_eq!(mat => x, y, err)` for all elements of matrices (anything with
///   `nrows`/`ncols` and `[(i, j)]` indexing)
///
/// The `iter`/`mat` forms accept a custom message too; the failing index is appended to it.
#[macro_export]
macro_rules! assert_approx_eq {
    (iter => $x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(x.len(), y.len(), "lengths differ");

        for (i, (x, y)) in x.iter().zip(y.iter()).enumerate() {
            $crate::assert_approx_eq!(*x, *y, $err, "at index {i}");
        }
    }};
    (iter => $x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(x.len(), y.len(), "lengths differ: {}", format_args!($($arg)+));

        for (i, (x, y)) in x.iter().zip(y.iter()).enumerate() {
            $crate::assert_approx_eq!(*x, *y, $err, "{} (at index {i})", format_args!($($arg)+));
        }
    }};
    (mat => $x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!((x.nrows(), x.ncols()), (y.nrows(), y.ncols()), "shapes differ");

        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                $crate::assert_approx_eq!(x[(i, j)], y[(i, j)], $err, "at ({i}, {j})");
            }
        }
    }};
    (mat => $x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(
            (x.nrows(), x.ncols()),
            (y.nrows(), y.ncols()),
            "shapes differ: {}",
            format_args!($($arg)+)
        );

        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                $crate::assert_approx_eq!(x[(i, j)], y[(i, j)], $err, "{} (at ({i}, {j}))", format_args!($($arg)+));
            }
        }
    }};
    ($x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y, err) = ($x, $y, $err);
        if !$crate::approx_eq!(x, y, err) {
            panic!("assertion `left ≈ right` failed (tolerance {err:e})\n  left: {x:e}\n right: {y:e}")
        }
    }};
    ($x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y, err) = ($x, $y, $err);
        if !$crate::approx_eq!(x, y, err) {
            panic!(
                "assertion `left ≈ right` failed (tolerance {err:e}): {}\n  left: {x:e}\n right: {y:e}",
                format_args!($($arg)+)
            )
        }
    }};
}

#[macro_export]
/// Checks whether two `f64` values are approximately equal.
///
/// The check is relative to the first argument, `|x - y| <= |x| err`, unless either value is
/// zero, where it is absolute, `|x - y| <= err`. Non-finite values are only equal to themselves
/// (infinities of the same sign); NaN is never equal.
///
/// # Syntax
///
/// - `approx_eq!(x, y, err)`
macro_rules! approx_eq {
    ($x:expr, $y:expr, $err:expr) => {{
        let (x, y): (f64, f64) = ($x, $y);

        if x == y {
            true
        } else if !x.is_finite() || !y.is_finite() {
            false
        } else {
            let scale = if x == 0. || y == 0. { 1. } else { x.abs() };

            (x - y).abs() <= scale * $err
        }
    }};
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{
        FRAC_PI_2,
        SQRT_2,
    };

    use crate::{
        RootError,
        brent_root_method,
        linspace,
        logspace,
    };

    #[test]
    fn test_grids() {
        let grid = linspace(1.0, 15.0, 6);
        let expected = vec![1.0, 3.8, 6.6, 9.4, 12.2, 15.0];

        assert_approx_eq!(iter => grid, expected, 1e-6);

        let grid = logspace(-2.0, 3.0, 4);
        let expected = vec![0.01, 0.46415888, 21.5443469, 1000.0];

        assert_approx_eq!(iter => grid, expected, 1e-6);

        assert_eq!(linspace(1.0, 15.0, 1), vec![1.0]);
        assert_eq!(logspace(2.0, 3.0, 1), vec![100.0]);
        assert!(linspace(1.0, 15.0, 0).is_empty());
        assert!(logspace(2.0, 3.0, 0).is_empty());
    }

    fn brent(f: impl Fn(f64) -> f64, lower: f64, upper: f64, err: f64) -> Result<f64, RootError> {
        brent_root_method([lower, f(lower)], [upper, f(upper)], f, err, 100)
    }

    #[test]
    fn test_brent_root_method() {
        type Case = (fn(f64) -> f64, f64, f64, f64);

        let err = 1e-12;
        // simple roots only: at multiple roots the step stop is documented to be inaccurate
        let cases: [Case; 7] = [
            (|x| x * x - 2., 0., 2., SQRT_2),
            (|x| x * x - 2., 2., 0., SQRT_2),
            (f64::cos, 0., 3., FRAC_PI_2),
            (|x| f64::tanh(5. * (x - 0.3)), -1., 2., 0.3),
            (|x| f64::exp(4. * (x - 0.3)) - 1., 0., 2., 0.3),
            // tiny values: products of function values underflow to zero
            (|x| 1e-200 * (0.5 - x), 0., 1., 0.5),
            (|x| 1e-200 * (x * x - 0.09), 0., 2., 0.3),
        ];

        for (f, lower, upper, root) in cases {
            let found = brent(f, lower, upper, err).unwrap();
            assert!((found - root).abs() <= err, "found {found}, expected {root}");
        }
    }

    #[test]
    fn test_brent_root_method_errors() {
        let f = |x: f64| x * x - 2.;

        assert_eq!(brent(f, 2., 3., 1e-12), Err(RootError::RootOutside));
        assert_eq!(brent(|_| f64::NAN, 0., 2., 1e-12), Err(RootError::RootOutside));
        assert_eq!(brent_root_method([1., 0.], [2., f(2.)], f, 1e-12, 100), Ok(1.));
        assert_eq!(brent_root_method([0., f(0.)], [2., 0.], f, 1e-12, 100), Ok(2.));
        assert_eq!(
            brent_root_method([0., f(0.)], [2., f(2.)], f, 1e-12, 2),
            Err(RootError::NoConvergence)
        );
    }

    #[test]
    fn test_approx_eq() {
        assert!(approx_eq!(1f64, 1.0 + 1e-10, 1e-9));
        assert!(!approx_eq!(1f64, 1.0 + 1e-8, 1e-9));
        assert!(approx_eq!(-1e10f64, -1e10 - 1., 1e-9));
        // absolute when either side is zero
        assert!(approx_eq!(0.0, 0.0, 1e-9));
        assert!(approx_eq!(0.0, 1e-10, 1e-9));
        assert!(approx_eq!(-1e-10, 0.0, 1e-9));
        assert!(!approx_eq!(0.0, 1e-8, 1e-9));
        // relative otherwise, even for tiny values
        assert!(!approx_eq!(1e-10, 2e-10, 1e-9));

        assert!(approx_eq!(f64::INFINITY, f64::INFINITY, 1e-9));
        assert!(!approx_eq!(f64::INFINITY, 1e300, 1e-9));
        assert!(!approx_eq!(f64::INFINITY, f64::NEG_INFINITY, 1e-9));
        assert!(!approx_eq!(f64::NAN, f64::NAN, 1e-9));
        assert!(!approx_eq!(1.0, f64::NAN, 1e-9));

        assert_approx_eq!(1.0, 1.0 + 1e-10, 1e-9);
        assert_approx_eq!(0.0, 1e-10, 1e-9, "absolute at zero");
        assert_approx_eq!(iter => vec![1.0, 2.0], [1.0, 2.0 + 1e-10], 1e-9);
        assert_approx_eq!(iter => [0.0, 2.0], &[1e-10, 2.0][..], 1e-9, "case {}", 1);
    }

    #[test]
    #[should_panic(expected = "assertion `left ≈ right` failed (tolerance 1e-9)\n  left: 1e0")]
    fn test_assert_approx_eq_fails() {
        assert_approx_eq!(1.0, 1.0 + 1e-8, 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): case 3 of 4\n")]
    fn test_assert_approx_eq_message() {
        let total = 4;
        assert_approx_eq!(1.0, 1.0 + 1e-8, 1e-9, "case {} of {total}", 3);
    }

    #[test]
    #[should_panic(expected = "failed")]
    fn test_assert_approx_eq_nan_fails() {
        assert_approx_eq!(f64::NAN, f64::NAN, 1e-9);
    }

    #[test]
    #[should_panic(expected = "lengths differ")]
    fn test_assert_approx_eq_iter_length() {
        assert_approx_eq!(iter => vec![1.0, 2.0], [1.0], 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): grid 2 (at index 1)")]
    fn test_assert_approx_eq_iter_message() {
        assert_approx_eq!(iter => [1.0, 2.0], [1.0, 2.1], 1e-9, "grid {}", 2);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn test_assert_approx_eq_mat() {
        let x = faer::mat![[1.0, 0.0], [2.0, 3.0]];

        assert_approx_eq!(mat => x, faer::mat![[1.0, 1e-10], [2.0, 3.0 + 1e-9]], 1e-9);
        assert_approx_eq!(mat => x, x.clone(), 1e-9, "same matrix");
    }

    #[cfg(feature = "faer")]
    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): step 7 (at (1, 0))")]
    fn test_assert_approx_eq_mat_message() {
        let x = faer::mat![[1.0, 0.0], [2.0, 3.0]];

        assert_approx_eq!(mat => x, faer::mat![[1.0, 0.0], [2.1, 3.0]], 1e-9, "step {}", 7);
    }

    #[cfg(feature = "faer")]
    #[test]
    #[should_panic(expected = "shapes differ")]
    fn test_assert_approx_eq_mat_shape() {
        assert_approx_eq!(mat => faer::Mat::<f64>::zeros(2, 2), faer::Mat::<f64>::zeros(2, 3), 1e-9);
    }
}
