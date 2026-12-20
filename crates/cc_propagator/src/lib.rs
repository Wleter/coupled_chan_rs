pub mod step_strategy;

#[cfg(feature = "multi_channel")]
pub mod multi_channel;
#[cfg(feature = "single_channel")]
pub mod single_channel;

pub trait Repr {}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ratio<T>(pub T);
impl<T> Repr for Ratio<T> {}

#[derive(Clone, Copy, Debug, Default)]
pub struct LogDeriv<T>(pub T);
impl<T> Repr for LogDeriv<T> {}

#[derive(Clone, Copy, Debug)]
pub enum Direction {
    Inwards,
    Outwards,
}

impl Direction {
    /// Returns the magnitude of `step` with the sign of the direction, negative inwards.
    pub(crate) fn signed_step(self, step: f64) -> f64 {
        match self {
            Direction::Inwards => -step.abs(),
            Direction::Outwards => step.abs(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Boundary<T> {
    pub r_start: f64,
    pub direction: Direction,
    pub value: T,
    pub derivative: T,
}

/// The condition a propagation starts from, turned into a [`Boundary`] for a given `W` by
/// `BoundaryCondition::single_channel_boundary` (feature `single_channel`) or
/// `BoundaryCondition::multi_channel_boundary` (feature `multi_channel`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BoundaryCondition {
    /// The WKB solution that decays away from the start: unit value and the derivative
    /// `±sqrt(max(-W, 0))` (per channel, in the eigenbasis of `W`), with the sign that makes it
    /// grow in the propagation direction. Suits starts deep in a classically forbidden region,
    /// where errors of the start decay during propagation; in an allowed region the derivative
    /// is zero.
    #[default]
    VanishingWkb,
    /// The given value and derivative (times the unit matrix for several channels), in units of
    /// `length^(-1/2)` and `length^(-3/2)`.
    Set {
        /// The value of the solution.
        value: f64,
        /// The radial derivative of the solution.
        derivative: f64,
    },
}

#[derive(Clone, Debug)]
pub struct Solution<R> {
    pub r: f64,
    pub dr: f64,
    pub sol: R,
}

pub trait Propagator<R: Repr> {
    fn step(&mut self) -> &Solution<R>;
    fn propagate_to(&mut self, r: f64) -> &Solution<R>;
}

/// Returns the signed length and the end radius of the step to take from `r` towards `r_target`,
/// which lies ahead in the direction of the proposed step `dr`.
///
/// Within `|dr|` of the target the step lands on it. Within `2 |dr|` it is half the remaining
/// distance, so the last step is at least `|dr| / 2` long; otherwise, or without a target, it is
/// `dr`.
///
/// Imbedding-type steps can lose ~`ε / |dr|` relative precision, so a step of the size of a
/// rounding error would lose all precision. Halving avoids it when `dr + 4e-15` is left after many
/// fixed steps. Returning `r_target` itself as the end radius avoids it when `r + (r_target - r)`
/// rounds to a value just before `r_target`.
///
/// The length is the distance between the rounded radii, which differs from `dr` by up to
/// `~ε |r|`. The difference is often the same in every fixed step, so with `dr` as the length the
/// propagated distance would drift away from the radius.
#[cfg(feature = "single_channel")]
pub(crate) fn step_towards(r: f64, r_target: Option<f64>, dr: f64) -> (f64, f64) {
    let r_end = match r_target {
        Some(r_target) if (r_target - r).abs() <= dr.abs() => r_target,
        Some(r_target) if (r_target - r).abs() < 2. * dr.abs() => r + (r_target - r) / 2.,
        _ => r + dr,
    };

    (r_end - r, r_end)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nodes(pub u64);

pub trait WithNodeCount {
    fn nodes(&self) -> Nodes;
}

pub trait WithConnectionWatcher<'a, T> {
    fn insert_watcher(&mut self, storage: &'a mut dyn ConnectionWatcher<T>);
}

pub trait ConnectionWatcher<T> {
    /// Called after each step from `r_{n-1}` to `r = r_n` with the connection `C_n` satisfying
    /// `psi(r_{n-1}) = C_n psi(r_n)`.
    fn connection_at(&mut self, r: f64, connection: &T);
}

pub struct WaveStorage<T> {
    /// Radii `r_n` at the end of each step.
    pub rs: Vec<f64>,
    /// Connections `C_n` with `psi(r_{n-1}) = C_n psi(r_n)`, where `r_n = rs[n]`.
    pub connections: Vec<T>,
}

impl<T> Default for WaveStorage<T> {
    fn default() -> Self {
        Self {
            rs: vec![],
            connections: vec![],
        }
    }
}

impl<T: Clone> ConnectionWatcher<T> for WaveStorage<T> {
    fn connection_at(&mut self, r: f64, connection: &T) {
        self.rs.push(r);
        self.connections.push(connection.clone());
    }
}

#[cfg(all(test, feature = "single_channel"))]
pub(crate) mod test_utils {
    use crate::Direction;
    use crate::step_strategy::{
        ConstRefStepStrat,
        LinearRefStepStrat,
    };

    /// Returns the direction of a propagation from `r_start` to `r_end`.
    pub fn direction(r_start: f64, r_end: f64) -> Direction {
        if r_end > r_start {
            Direction::Outwards
        } else {
            Direction::Inwards
        }
    }

    /// Returns the largest of non-negative `errors`, or NaN if any of them is NaN (which
    /// [`f64::max`] would skip).
    pub fn max_error(errors: impl IntoIterator<Item = f64>) -> f64 {
        errors
            .into_iter()
            .fold(0., |max, error| if error.is_nan() || error > max { error } else { max })
    }

    /// Step strategies of the accuracy tables for the constant-reference and Numerov propagators,
    /// with `dr_max` equal to the step at a local wavelength of 10.
    pub fn const_ref_grid() -> Vec<ConstRefStepStrat> {
        let mut grid = vec![];
        for wave_ratio in [100., 400., 1000.] {
            for dr_min in [1e-5, 1e-4, 1e-3] {
                grid.push(ConstRefStepStrat::LocalWavelength {
                    dr_min,
                    dr_max: 10. / wave_ratio,
                    wave_ratio,
                });
            }
        }

        grid
    }

    /// Step strategies of the accuracy tables for the Airy propagators.
    pub fn linear_ref_grid(dr_max: f64) -> Vec<LinearRefStepStrat> {
        let mut grid = vec![];
        for tolerance in [1e-5, 1e-7, 1e-9] {
            for dr_min in [1e-5, 1e-4, 1e-3] {
                grid.push(LinearRefStepStrat::ErrorEstimated {
                    tolerance,
                    dr_min,
                    dr_max,
                    damp_towards_origin: false,
                });
            }
        }

        grid
    }

    /// Returns start points near `r_start`, over which the accuracy tables take the typical and the
    /// worst error: round-off can make a single run much more accurate than its neighbours.
    pub fn start_sweep(r_start: f64) -> impl Iterator<Item = f64> {
        (0..5).map(move |i| r_start * (1. + 0.01 * i as f64))
    }

    /// Prints the header of the rows of [`print_accuracy_row`].
    pub fn print_accuracy_header(title: &str) {
        println!("\n{title}");
        println!("{:>8} {:>8} {:>8} {:>8}", "end typ", "worst", "wave typ", "worst");
    }

    /// Prints the median and the largest of the (end solution, wavefunction) `errors`. Two digits
    /// keep rounding noise out of a diff between two runs.
    pub fn print_accuracy_row(label: &str, errors: Vec<(f64, f64)>) {
        let (end, wave): (Vec<f64>, Vec<f64>) = errors.into_iter().unzip();
        let [end, wave] = [end, wave].map(|mut errors| {
            let worst = max_error(errors.iter().copied());
            errors.sort_by(f64::total_cmp);

            format!("{:>8.1e} {worst:>8.1e}", errors[errors.len() / 2])
        });

        println!("{end} {wave}  {label}");
    }

    /// The 45° rotation `U` used to couple two channels in the multi-channel tests.
    #[cfg(feature = "multi_channel")]
    pub fn rotation() -> crate::multi_channel::Matrix {
        faer::mat![[1., 1.], [-1., 1.]] / f64::sqrt(2.)
    }

    /// Returns `U diag(d1, d2) U^T` for the [`rotation`] `U`.
    #[cfg(feature = "multi_channel")]
    pub fn rotate_diag(d1: f64, d2: f64) -> crate::multi_channel::Matrix {
        let u = rotation();
        &u * faer::mat![[d1, 0.], [0., d2]] * u.transpose()
    }

    /// A single-channel `W(r)` with the analytic solution `(psi, psi')` of `psi'' = -W psi`.
    pub struct AnalyticChannel {
        pub w: Box<dyn Fn(f64) -> f64>,
        pub wave: Box<dyn Fn(f64) -> (f64, f64)>,
    }

    impl AnalyticChannel {
        /// `W = -s (r - r_t)` with the solution `Ai(c (r - r_t))`, `c = s^(1/3)`; classically
        /// allowed for `r < r_t` if `s > 0`.
        pub fn linear(s: f64, r_t: f64) -> Self {
            let c = s.cbrt();

            Self {
                w: Box::new(move |r| -s * (r - r_t)),
                wave: Box::new(move |r| {
                    let airy = cc_math_utils::airy::eval_airy(c * (r - r_t));

                    (airy.ai(), c * airy.ai_deriv())
                }),
            }
        }

        /// `W = k² - l(l + 1) / r²` with the solution `cos(eta) j_l(kr) + sin(eta) n_l(kr)` in
        /// the Riccati–Bessel functions.
        pub fn free(k: f64, l: u32, eta: f64) -> Self {
            use cc_math_utils::bessel::{
                riccati_j_deriv,
                riccati_n_deriv,
            };

            Self {
                w: Box::new(move |r| k * k - (l * (l + 1)) as f64 / (r * r)),
                wave: Box::new(move |r| {
                    let (j, j_deriv) = riccati_j_deriv(l, k * r);
                    let (n, n_deriv) = riccati_n_deriv(l, k * r);

                    (eta.cos() * j + eta.sin() * n, k * (eta.cos() * j_deriv + eta.sin() * n_deriv))
                }),
            }
        }

        /// Constant closed channel `W = -kappa²` with the solution `e^(kappa (r - r0))`, which
        /// dominates outward propagation for `kappa > 0` and inward propagation for `kappa < 0`.
        #[cfg(feature = "multi_channel")]
        pub fn closed(kappa: f64, r0: f64) -> Self {
            Self {
                w: Box::new(move |_| -kappa * kappa),
                wave: Box::new(move |r| {
                    let psi = (kappa * (r - r0)).exp();

                    (psi, kappa * psi)
                }),
            }
        }

        /// Zero-energy s-wave in `V = -1/r^n` (`W = 1/r^n`) with a hard wall at `r0`:
        ///
        /// ```text
        /// psi(r) = sqrt(r) [Y_nu(x0) J_nu(x) - J_nu(x0) Y_nu(x)],
        /// x = beta r^(-(n - 2)/2), beta = 2 / (n - 2), nu = 1 / (n - 2), x0 = x(r0).
        /// ```
        pub fn power_law(n: i32, r0: f64) -> Self {
            use puruspe::besseljy;

            let nu = 1. / (n - 2) as f64;
            let x = move |r: f64| 2. * nu * r.powf(-1. / (2. * nu));
            let (j0, y0, _, _) = besseljy(nu, x(r0));

            Self {
                w: Box::new(move |r| r.powi(-n)),
                wave: Box::new(move |r| {
                    let x = x(r);
                    let (j, y, j_deriv, y_deriv) = besseljy(nu, x);
                    let z = y0 * j - j0 * y;
                    let z_deriv = y0 * j_deriv - j0 * y_deriv;

                    // d/dr [sqrt(r) Z(x)] with dx/dr = -x / (2 nu r)
                    (r.sqrt() * z, (z - x / nu * z_deriv) / (2. * r.sqrt()))
                }),
            }
        }

        /// Returns `psi'(r) / psi(r)` and the scale of its errors, `max(|psi' / psi|, sqrt|W|)`,
        /// which stays meaningful near the zeros of `psi` and `psi'`.
        pub fn log_deriv(&self, r: f64) -> (f64, f64) {
            let (psi, psi_deriv) = (self.wave)(r);
            let log_deriv = psi_deriv / psi;

            (log_deriv, log_deriv.abs().max((self.w)(r).abs().sqrt()))
        }

        /// Returns `psi(r) / psi(r - dr)` and the scale of its errors, `max(|ratio|, 1)`.
        pub fn ratio(&self, r: f64, dr: f64) -> (f64, f64) {
            let ratio = (self.wave)(r).0 / (self.wave)(r - dr).0;

            (ratio, ratio.abs().max(1.))
        }

        /// Returns the local amplitude `sqrt(psi² + psi'² / |W|)`, the scale of the errors of
        /// `psi(r)`; it is the WKB amplitude in open channels and does not vanish at the zeros of
        /// `psi`.
        pub fn amplitude(&self, r: f64) -> f64 {
            let (psi, psi_deriv) = (self.wave)(r);

            psi.hypot(psi_deriv / (self.w)(r).abs().sqrt())
        }

        /// Returns the number of zeros of `psi` between `r_a` and `r_b`, as the sign changes on a
        /// uniform grid finer than the half-wavelengths in the tests (at least 0.065, for `1/r^6`
        /// at `r = 0.275`, against a spacing of at most 0.015).
        pub fn zeros(&self, r_a: f64, r_b: f64) -> u64 {
            const POINTS: usize = 2_000;

            let psi: Vec<f64> = (0..=POINTS)
                .map(|i| (self.wave)(r_a + (r_b - r_a) * i as f64 / POINTS as f64).0)
                .collect();
            psi.windows(2).filter(|pair| pair[0] * pair[1] < 0.).count() as u64
        }
    }

    impl crate::single_channel::WFunction for AnalyticChannel {
        fn value(&self, r: f64) -> f64 {
            (self.w)(r)
        }
    }
}

#[cfg(all(test, feature = "single_channel"))]
mod tests {
    use super::*;

    #[test]
    fn test_step_towards() {
        // `6 + (-1.3 - 6)` rounds to the neighbour of `-1.3`
        assert_ne!(6. + (-1.3 - 6.), -1.3);

        // (r, r_target, dr, (expected step, expected end))
        let cases = [
            (1., Some(10.), 1., (1., 2.)),
            (1., Some(1.5), 1., (0.5, 1.5)),
            (1., Some(2.), 1., (1., 2.)),
            (1., Some(2.5), 1., (0.75, 1.75)),
            (1., Some(3.), 1., (1., 2.)),
            // a rounding remainder is split instead of leaving a last step of 4e-15
            (0., Some(1. + 4e-15), 1., ((1. + 4e-15) / 2., (1. + 4e-15) / 2.)),
            (1., Some(-0.5), -1., (-0.75, 0.25)),
            (1., Some(0.5), -1., (-0.5, 0.5)),
            // the end is the target itself, not the rounded sum
            (6., Some(-1.3), -8., (-1.3 - 6., -1.3)),
            (1., None, 1., (1., 2.)),
            (1., None, -1., (-1., 0.)),
        ];

        for (r, r_target, dr, expected) in cases {
            assert_eq!(
                step_towards(r, r_target, dr),
                expected,
                "r = {r}, r_target = {r_target:?}, dr = {dr}"
            );
        }
    }
}
