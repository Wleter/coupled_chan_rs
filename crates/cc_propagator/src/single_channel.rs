use crate::{
    Boundary,
    BoundaryCondition,
    Direction,
    LogDeriv,
    Propagator,
    WaveStorage,
    WithConnectionWatcher,
    WithNodeCount,
};

pub mod airy;
pub(crate) mod imbedding;
pub mod log_derivative;
pub mod numerov;

pub trait SingleChanLogDerivPropagator<'a>:
    Propagator<LogDeriv<f64>> + WithNodeCount + WithConnectionWatcher<'a, f64>
{
}
impl<'a, T: Propagator<LogDeriv<f64>> + WithNodeCount + WithConnectionWatcher<'a, f64>> SingleChanLogDerivPropagator<'a>
    for T
{
}

/// A single-channel log-derivative method with its step strategy, which creates propagators.
pub trait SingleChanLogDerivMethod {
    /// Returns a propagator through `w` that starts from `boundary`.
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: Boundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a>;
}

/// Trait for representing W function
/// in an equation y''(x) + W(x) y(x) = 0
pub trait WFunction {
    fn value(&self, r: f64) -> f64;
}

impl BoundaryCondition {
    /// Returns the single-channel boundary at `r` for a propagation in `direction` through `w`.
    pub fn single_channel_boundary(&self, r: f64, direction: Direction, w: &impl WFunction) -> Boundary<f64> {
        let (value, derivative) = match *self {
            BoundaryCondition::VanishingWkb => {
                let kappa = (-w.value(r)).max(0.).sqrt();
                let derivative = match direction {
                    Direction::Outwards => kappa,
                    Direction::Inwards => -kappa,
                };

                (1., derivative)
            }
            BoundaryCondition::Set { value, derivative } => (value, derivative),
        };

        Boundary {
            r_start: r,
            direction,
            value,
            derivative,
        }
    }
}

/// Returns the wavelength `2 pi / sqrt(|W|)` of a solution in a constant `W`.
#[inline]
pub(crate) fn local_wavelength(w_function: f64) -> f64 {
    2. * std::f64::consts::PI / w_function.abs().sqrt()
}

impl WaveStorage<f64> {
    /// Reconstructs the wavefunction at the stored radii.
    ///
    /// `wave_init` is the wavefunction at the first stored radius, or at the last one if
    /// `last_first` is `true`. Returns the radii and the values, ordered starting from that radius.
    pub fn reconstruct(&self, wave_init: f64, last_first: bool) -> (Vec<f64>, Vec<f64>) {
        if self.rs.is_empty() {
            return (vec![], vec![]);
        }

        let mut values = Vec::with_capacity(self.connections.len());
        let mut wave_recent = wave_init;

        values.push(wave_recent);
        let rs = if last_first {
            for c in self.connections.iter().skip(1).rev() {
                wave_recent *= c;
                values.push(wave_recent)
            }

            self.rs.iter().rev().copied().collect()
        } else {
            for c in self.connections.iter().skip(1) {
                wave_recent /= c;
                values.push(wave_recent)
            }
            self.rs.clone()
        };

        (rs, values)
    }
}

/// Comparisons with analytic solutions of `psi'' = -W psi`.
#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cc_math_utils::airy::eval_airy;
    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::single_channel::airy::AiryLogDerivative;
    use crate::single_channel::log_derivative::LogDerivative;
    use crate::single_channel::numerov::RatioNumerov;
    use crate::step_strategy::{
        ConstRefStepStrat,
        LinearRefStepStrat,
    };
    use crate::test_utils::{
        AnalyticChannel,
        const_ref_grid,
        direction,
        linear_ref_grid,
        max_error,
        print_accuracy_header,
        print_accuracy_row,
        start_sweep,
    };
    use crate::{
        Boundary,
        Direction,
        Nodes,
    };

    struct FuncW<F>(F);

    impl<F: Fn(f64) -> f64> WFunction for FuncW<F> {
        fn value(&self, r: f64) -> f64 {
            (self.0)(r)
        }
    }

    #[derive(Clone, Debug)]
    enum Method {
        Numerov(ConstRefStepStrat),
        LogDerivative(ConstRefStepStrat),
        Airy(LinearRefStepStrat),
    }

    fn const_ref_step() -> ConstRefStepStrat {
        ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-4,
            dr_max: 1e-2,
            wave_ratio: 1000.,
        }
    }

    fn linear_ref_step() -> LinearRefStepStrat {
        LinearRefStepStrat::ErrorEstimated {
            tolerance: 1e-8,
            dr_min: 1e-3,
            dr_max: 1.,
            damp_towards_origin: false,
        }
    }

    /// Solution at the end of the propagation.
    enum End {
        /// `psi'(r) / psi(r)`.
        LogDeriv { r: f64, value: f64 },
        /// `psi(r) / psi(r - dr)`.
        Ratio { r: f64, dr: f64, value: f64 },
    }

    /// Propagates the solution of `channel` from `r_start` to `r_end`, recording the connections
    /// in `storage`. Returns the end solution and the node count, which Numerov does not keep.
    fn propagate(
        method: &Method,
        channel: &AnalyticChannel,
        r_start: f64,
        r_end: f64,
        storage: &mut WaveStorage<f64>,
    ) -> (End, Option<Nodes>) {
        let (value, derivative) = (channel.wave)(r_start);
        let boundary = Boundary {
            r_start,
            direction: direction(r_start, r_end),
            value,
            derivative,
        };

        match method {
            Method::Numerov(step) => {
                let mut numerov = RatioNumerov::new(channel, step.clone(), boundary);
                numerov.insert_watcher(storage);
                let sol = numerov.propagate_to(r_end);
                // Numerov holds the ratio of `F = (1 + dr^2 W / 12) psi`
                let f = |r: f64| 1. + sol.dr * sol.dr / 12. * channel.value(r);
                let end = End::Ratio {
                    r: sol.r,
                    dr: sol.dr,
                    value: sol.sol.0 * f(sol.r - sol.dr) / f(sol.r),
                };

                (end, None)
            }
            Method::LogDerivative(step) => {
                propagate_log_deriv(LogDerivative::new(channel, step.clone(), boundary), storage, r_end)
            }
            Method::Airy(step) => {
                propagate_log_deriv(AiryLogDerivative::new(channel, step.clone(), boundary), storage, r_end)
            }
        }
    }

    fn propagate_log_deriv<'a>(
        mut propagator: impl SingleChanLogDerivPropagator<'a>,
        storage: &'a mut WaveStorage<f64>,
        r_end: f64,
    ) -> (End, Option<Nodes>) {
        propagator.insert_watcher(storage);
        let sol = propagator.propagate_to(r_end);
        let end = End::LogDeriv {
            r: sol.r,
            value: sol.sol.0,
        };

        (end, Some(propagator.nodes()))
    }

    /// Returns the error of `end` relative to its scale (see [`AnalyticChannel::log_deriv`] and
    /// [`AnalyticChannel::ratio`]).
    fn end_error(end: End, channel: &AnalyticChannel) -> f64 {
        let (value, (expected, scale)) = match end {
            End::LogDeriv { r, value } => (value, channel.log_deriv(r)),
            End::Ratio { r, dr, value } => (value, channel.ratio(r, dr)),
        };

        (value - expected).abs() / scale
    }

    /// Returns the largest error of the wavefunction reconstructed from `storage`, starting from
    /// the exact value at either end, relative to [`AnalyticChannel::amplitude`].
    fn reconstruction_error(storage: &WaveStorage<f64>, channel: &AnalyticChannel) -> f64 {
        max_error([false, true].into_iter().flat_map(|last_first| {
            let r_init = if last_first {
                *storage.rs.last().unwrap()
            } else {
                storage.rs[0]
            };
            let (rs, values) = storage.reconstruct((channel.wave)(r_init).0, last_first);

            rs.into_iter()
                .zip(values)
                .map(|(r, value)| (value - (channel.wave)(r).0).abs() / channel.amplitude(r))
        }))
    }

    /// Propagates the solution of `channel` from `r_start` to `r_end`. Returns the errors of the
    /// end solution and of the reconstructed wavefunction, and the node count.
    fn propagation_errors(
        method: &Method,
        channel: &AnalyticChannel,
        r_start: f64,
        r_end: f64,
    ) -> ((f64, f64), Option<Nodes>) {
        let mut storage = WaveStorage::default();
        let (end, nodes) = propagate(method, channel, r_start, r_end, &mut storage);

        ((end_error(end, channel), reconstruction_error(&storage, channel)), nodes)
    }

    /// A channel propagated between the ends of `range`, in both directions.
    struct Case {
        label: String,
        channel: AnalyticChannel,
        range: (f64, f64),
    }

    impl Case {
        fn both_directions(&self) -> [(f64, f64); 2] {
            let (r_a, r_b) = self.range;

            [(r_a, r_b), (r_b, r_a)]
        }
    }

    /// `W = -(r - 7)` has the solution `Ai(r - 7)`, which crosses the turning point at `r = 7`.
    fn linear() -> Vec<Case> {
        vec![Case {
            label: "linear".to_string(),
            channel: AnalyticChannel::linear(1., 7.),
            range: (1., 8.5),
        }]
    }

    /// Free waves `cos(eta) j_l(kr) + sin(eta) n_l(kr)` for several `l` and phases.
    fn free_waves() -> Vec<Case> {
        let mut cases = vec![];
        for l in 0..=3 {
            for eta in [0., 0.6, 2., PI / 2.] {
                cases.push(Case {
                    label: format!("l = {l}, eta = {eta}"),
                    channel: AnalyticChannel::free(1.3, l, eta),
                    range: (2., 40.),
                });
            }
        }

        cases
    }

    /// Zero-energy s-wave in `W = 1/r^n` with a hard wall at `r0` (see
    /// [`AnalyticChannel::power_law`]), between `1.1 r0`, where `psi` is not zero, and `r`.
    fn power_laws() -> Vec<Case> {
        let mut cases = vec![];
        for (n, r0) in [(4, 0.2), (6, 0.3)] {
            for r in [1., 5., 30.] {
                cases.push(Case {
                    label: format!("n = {n}"),
                    channel: AnalyticChannel::power_law(n, r0),
                    range: (1.1 * r0, r),
                });
            }
        }

        cases
    }

    /// Compares the end solution, the reconstructed wavefunction and the node count of each case
    /// with the exact ones.
    fn check(method: &Method, cases: Vec<Case>, (tolerance, wave_tolerance): (f64, f64)) {
        for case in &cases {
            for (r_start, r_end) in case.both_directions() {
                let label = format!("{method:?}, {}, {r_start} -> {r_end}", case.label);
                let ((error, wave_error), nodes) = propagation_errors(method, &case.channel, r_start, r_end);

                assert_approx_eq!(error, 0., tolerance, "{label}");
                assert_approx_eq!(wave_error, 0., wave_tolerance, "{label}");
                if let Some(nodes) = nodes {
                    assert_eq!(nodes, Nodes(case.channel.zeros(r_start, r_end)), "{label}");
                }
            }
        }
    }

    // The tolerances are (end solution, reconstructed wavefunction). The Numerov ratio is a local
    // quantity, nearly insensitive to the accumulated phase error that the wavefunction shows.

    #[test]
    fn test_analytic_numerov() {
        let method = Method::Numerov(const_ref_step());

        check(&method, linear(), (1e-11, 1e-9));
        check(&method, free_waves(), (1e-8, 1e-7));
        check(&method, power_laws(), (3e-9, 3e-7));
    }

    #[test]
    fn test_analytic_log_derivative() {
        let method = Method::LogDerivative(const_ref_step());

        check(&method, linear(), (1e-9, 1e-9));
        check(&method, free_waves(), (1e-9, 1e-9));
        check(&method, power_laws(), (1e-9, 2e-9));
    }

    #[test]
    fn test_analytic_airy() {
        let method = Method::Airy(linear_ref_step());

        check(&method, linear(), (1e-12, 1e-12));
        check(&method, free_waves(), (3e-8, 3e-8));
        check(&method, power_laws(), (2e-9, 3e-9));
    }

    /// Prints the typical and the worst errors of every propagator over the analytic cases, both
    /// directions and nearby start points, for a grid of step settings. Compare the output of two
    /// commits to see how a change affects the accuracy.
    #[test]
    #[ignore = "prints a table; run in release mode with `accuracy_table -- --ignored --nocapture --test-threads=1`"]
    fn accuracy_table() {
        let methods: Vec<Method> = const_ref_grid()
            .into_iter()
            .map(Method::Numerov)
            .chain(const_ref_grid().into_iter().map(Method::LogDerivative))
            .chain(linear_ref_grid(1.).into_iter().map(Method::Airy))
            .collect();

        for (title, cases) in [
            ("linear", linear()),
            ("free waves", free_waves()),
            ("power laws", power_laws()),
        ] {
            print_accuracy_header(&format!("single channel, {title}"));

            for method in &methods {
                let mut errors = vec![];
                for case in &cases {
                    for (r_start, r_end) in case.both_directions() {
                        errors.extend(
                            start_sweep(r_start).map(|r_start| propagation_errors(method, &case.channel, r_start, r_end).0),
                        );
                    }
                }
                print_accuracy_row(&format!("{method:?}"), errors);
            }
        }
    }

    /// The Numerov step doubles from `dr_min` until doubling would exceed
    /// `wavelength / wave_ratio`: for `k = 5`, `1e-8 * 2^16 = 6.5536e-4`. The factors
    /// `f = 1 + dr^2 W / 12` of the doubled steps must stay accurate although `dr^2 W / 12` is
    /// comparable to the rounding error of `f` at `dr_min`.
    ///
    /// Regression: doubling rescaled `f` as `4 f - 3`, which multiplies its rounding error by 4
    /// per doubling; the wavefunction error here was 1.2e-5.
    #[test]
    fn test_numerov_step_doubling() {
        let channel = AnalyticChannel::free(5., 0, 0.4);
        let step = ConstRefStepStrat::LocalWavelength {
            dr_min: 1e-8,
            dr_max: 1e-3,
            wave_ratio: 1000.,
        };
        let (value, derivative) = (channel.wave)(2.);
        let boundary = Boundary {
            r_start: 2.,
            direction: Direction::Inwards,
            value,
            derivative,
        };
        let mut storage = WaveStorage::default();
        let mut numerov = RatioNumerov::new(&channel, step, boundary);
        numerov.insert_watcher(&mut storage);
        let sol = numerov.propagate_to(2. - PI / 15.).clone();

        assert_approx_eq!(sol.dr, -6.5536e-4, 1e-10);
        // the `F` factors of the Numerov ratio cancel for a constant `W`
        let (expected, scale) = channel.ratio(sol.r, sol.dr);
        assert_approx_eq!((sol.sol.0 - expected) / scale, 0., 1e-8);
        assert_approx_eq!(reconstruction_error(&storage, &channel), 0., 1e-8);
    }

    /// For a linear `W` the estimate of `W''` vanishes, so the error-estimated step grows to
    /// `dr_max`, and the propagator stays exact.
    #[test]
    fn test_airy_error_estimated_linear() {
        let channel = AnalyticChannel::linear(1., 0.);
        let (value, derivative) = (channel.wave)(-6.);
        let boundary = Boundary {
            r_start: -6.,
            direction: Direction::Outwards,
            value,
            derivative,
        };
        let step = LinearRefStepStrat::ErrorEstimated {
            tolerance: 1e-10,
            dr_min: 1e-3,
            dr_max: 1.,
            damp_towards_origin: false,
        };
        let mut airy = AiryLogDerivative::new(&channel, step, boundary);

        // the step at most doubles, so 1e-3 -> 1 takes 10 steps
        for _ in 0..12 {
            airy.step();
        }
        assert_eq!(airy.step().dr, 1.);

        let sol = airy.propagate_to(1.5);
        assert_approx_eq!(sol.sol.0, channel.log_deriv(1.5).0, 1e-10);
    }

    /// The Airy propagator is exact for a linear `W` at any step size, so the node count must not
    /// depend on it, including steps longer than half a wavelength. The sweep of start points moves
    /// the nodes relative to the ends of the steps.
    ///
    /// Regression: each step added at most one node, so 3 zeros of `Ai` within a single step of 7.5
    /// were counted as 0.
    #[test]
    fn test_airy_node_count_long_steps() {
        let cases = [
            // across the turning point, with `W' < 0` and `W' > 0`
            (AnalyticChannel::linear(1., 0.), -6., 1.5),
            (AnalyticChannel::linear(-1., 0.), -1.5, 6.),
            // asymptotic branch of `get_imbeddings`, up to 19 zeros in a step
            (AnalyticChannel::linear(1., 0.), -40., -30.),
            // constant `W`
            (AnalyticChannel::free(1.3, 0, 0.6), 2., 12.),
        ];

        for (i, (channel, r_a, r_b)) in cases.iter().enumerate() {
            for shift in (0..20).map(|j| 0.05 * j as f64) {
                let (r_a, r_b) = (r_a + shift, *r_b);

                for (r_start, r_end) in [(r_a, r_b), (r_b, r_a)] {
                    for dr in [0.5, 1.5, 2.5, 10.] {
                        let (value, derivative) = (channel.wave)(r_start);
                        let boundary = Boundary {
                            r_start,
                            direction: direction(r_start, r_end),
                            value,
                            derivative,
                        };
                        let mut airy = AiryLogDerivative::new(channel, LinearRefStepStrat::Fixed { dr }, boundary);
                        airy.propagate_to(r_end);

                        let expected = Nodes(channel.zeros(r_start, r_end));
                        assert_eq!(airy.nodes(), expected, "case {i}, {r_start} -> {r_end}, dr = {dr}");
                    }
                }
            }
        }
    }

    /// The log-derivative propagator uses the constant `W` as its reference, so it is exact for
    /// `psi = cos(k r + 0.4)` up to rounding. Fixed steps of 0.1 from `-6` leave `dr + O(1e-15)`
    /// before `1.5`, which must not become a last step of `O(1e-15)`.
    ///
    /// Regression: each step lost `~ε / dr` to cancellation, giving an error of `~1e-13 / dr²`.
    #[test]
    fn test_log_derivative_fixed_steps() {
        let k = 1.3;
        let w = FuncW(|_| k * k);
        let wave = |r: f64| ((k * r + 0.4).cos(), -k * (k * r + 0.4).sin());

        for (direction, r_start, r_end) in [(Direction::Outwards, -6., 1.5), (Direction::Inwards, 1.5, -6.)] {
            for dr in [0.1, 0.01, 1e-3] {
                let (value, derivative) = wave(r_start);
                let boundary = Boundary {
                    r_start,
                    direction,
                    value,
                    derivative,
                };
                let mut propagator = LogDerivative::new(&w, ConstRefStepStrat::Fixed { dr }, boundary);
                let sol = propagator.propagate_to(r_end);

                let (value, derivative) = wave(r_end);
                assert_eq!(sol.r, r_end, "{direction:?}, dr = {dr}");
                assert_approx_eq!(sol.sol.0, derivative / value, 1e-12, "{direction:?}, dr = {dr}");
            }
        }
    }

    /// Free motion with `W = 0`, `psi = 1 + r / 2`, for which both references are exact.
    ///
    /// Regression: `k / tan(k dr)` was NaN for `k = 0`, and the Airy propagator replaced `W' = 0`
    /// by a tiny value, with an error of 4e-5 at `dr = 0.01`.
    #[test]
    fn test_zero_w() {
        let w = FuncW(|_| 0.);
        let wave = |r: f64| (1. + r / 2., 0.5);

        for (direction, r_start, r_end) in [(Direction::Outwards, 1., 11.), (Direction::Inwards, 11., 1.)] {
            for dr in [1., 0.1, 0.01] {
                let boundary = || {
                    let (value, derivative) = wave(r_start);

                    Boundary {
                        r_start,
                        direction,
                        value,
                        derivative,
                    }
                };
                let log_derivative = LogDerivative::new(&w, ConstRefStepStrat::Fixed { dr }, boundary())
                    .propagate_to(r_end)
                    .sol
                    .0;
                let airy = AiryLogDerivative::new(&w, LinearRefStepStrat::Fixed { dr }, boundary())
                    .propagate_to(r_end)
                    .sol
                    .0;

                let (value, derivative) = wave(r_end);
                assert_approx_eq!(log_derivative, derivative / value, 1e-12, "{direction:?}, dr = {dr}");
                assert_approx_eq!(airy, derivative / value, 1e-12, "{direction:?}, dr = {dr}");
            }
        }
    }

    /// Targets comparable to the step, for which `r + (r_end - r)` may round to a value other than
    /// `r_end`: the propagation must end at `r_end`, without a further step of the size of the
    /// rounding error.
    ///
    /// Regression: the propagation stopped just before `r_end` and took a last step of ~`1e-17`,
    /// which lost all precision.
    #[test]
    fn test_propagate_to_small_radius() {
        let channel = AnalyticChannel::free(1.3, 0, 0.6);

        for method in [Method::LogDerivative(const_ref_step()), Method::Airy(linear_ref_step())] {
            for r_end in (1..=40).map(|i| 1e-3 * i as f64) {
                let mut storage = WaveStorage::default();
                let (end, nodes) = propagate(&method, &channel, 2., r_end, &mut storage);

                assert_approx_eq!(end_error(end, &channel), 0., 1e-8, "{method:?}, r_end = {r_end}");
                let shortest = storage.rs.windows(2).map(|r| r[0] - r[1]).fold(f64::INFINITY, f64::min);
                assert_eq!(storage.rs.last(), Some(&r_end), "{method:?}, r_end = {r_end}");
                assert!(shortest > 4e-5, "{method:?}, r_end = {r_end}, shortest step {shortest}");
                assert_eq!(nodes, Some(Nodes(channel.zeros(2., r_end))), "{method:?}, r_end = {r_end}");
            }
        }
    }

    /// The Airy propagator is exact for a linear `W` at any step size, so only rounding remains.
    /// With `dr = 0.1` and `0.01`, rounding drift leaves `dr + O(1e-15)` before the end, which must
    /// not become a last step of `O(1e-15)`.
    ///
    /// Regression: as for `test_log_derivative_fixed_steps`.
    #[test]
    fn test_airy_linear_fixed_steps() {
        let channel = AnalyticChannel::linear(1., 0.);

        for (direction, r_start, r_end) in [(Direction::Outwards, -6., 1.5), (Direction::Inwards, 1.5, -6.)] {
            for dr in [1., 0.25, 0.1, 0.01, 1e-3] {
                let (value, derivative) = (channel.wave)(r_start);
                let boundary = Boundary {
                    r_start,
                    direction,
                    value,
                    derivative,
                };
                let mut airy = AiryLogDerivative::new(&channel, LinearRefStepStrat::Fixed { dr }, boundary);
                let sol = airy.propagate_to(r_end);

                assert_eq!(sol.r, r_end, "{direction:?}, dr = {dr}");
                assert_approx_eq!(sol.sol.0, channel.log_deriv(r_end).0, 1e-11, "{direction:?}, dr = {dr}");
            }
        }
    }

    /// One step for `W = -s r`, whose solutions are `cos(eta) Ai(c r) + sin(eta) Bi(c r)` with
    /// `c = s^(1/3)`. The step goes from `x` to `y` in the Airy argument `c r`, which selects the
    /// branch of `get_imbeddings`; several `eta` determine the whole step map.
    ///
    /// A long step within `x > 0` is well conditioned only for the solution that grows along it,
    /// `Bi` outwards and `Ai` inwards; any other loses the decaying part to rounding at the start.
    ///
    /// Regression: the asymptotic branch was chosen by `|x| >= 20` alone, which gave errors of
    /// `O(1)` or NaN for steps ending at `|y| < 20` and 3e-4 for `x = -40 -> -20`, where the
    /// expansion of `y4` in `dx / y = 1` does not converge.
    #[test]
    fn test_airy_single_step_branches() {
        let step_error = |s: f64, x: f64, y: f64, eta: f64| {
            let c = f64::cbrt(s);
            let w = FuncW(move |r: f64| -s * r);
            let wave = |r: f64| {
                let airy = eval_airy(c * r);

                (
                    eta.cos() * airy.ai() + eta.sin() * airy.bi(),
                    c * (eta.cos() * airy.ai_deriv() + eta.sin() * airy.bi_deriv()),
                )
            };

            let (r_start, r_end) = (x / c, y / c);
            let dr = (r_end - r_start).abs();

            let (value, derivative) = wave(r_start);
            let boundary = Boundary {
                r_start,
                direction: direction(r_start, r_end),
                value,
                derivative,
            };
            let mut airy = AiryLogDerivative::new(&w, LinearRefStepStrat::Fixed { dr }, boundary);
            let sol = airy.step();

            let (value, derivative) = wave(sol.r);
            let expected = derivative / value;
            // the scale of `AnalyticChannel::log_deriv`: `y = -1` is close to a zero of `Ai'`
            let scale = expected.abs().max(w.value(sol.r).abs().sqrt());

            (sol.sol.0 - expected) / scale
        };

        // (s, x, y, tolerance)
        let cases = [
            (1., 1., 2., 1e-12),    // x, y >= 0
            (1., -3., -2., 1e-12),  // x, y < 0
            (1., -6., -1., 1e-12),  // x, y < 0 across the switch of `eval_airy` at -5
            (1., -0.5, 0.5, 1e-12), // x < 0 <= y
            (1., 0.5, -0.5, 1e-12), // x >= 0 > y, inwards
            (-1., -3., -2., 1e-12), // W' > 0
            (-1., -0.5, 0.5, 1e-12),
            (8., 20.5, 21.5, 1e-10), // asymptotic, x >= 20
            (8., 21.5, 20.5, 1e-10),
            (8., 19.5, 20.5, 1e-10),   // into the asymptotic region
            (8., -21.5, -20.5, 1e-12), // asymptotic, x <= -20
            (8., -20.5, -21.5, 1e-12),
            (8., -20.5, -19.5, 1e-12),
            (-8., -21.5, -20.5, 1e-12),
            (1., -21., -10., 1e-12), // long steps from x <= -20, general branches
            (1., -25., -12., 1e-12),
            (1., -40., -20., 1e-12),
            (1., -21., 0.5, 1e-12),
            (1., -100., -50., 1e-12),
        ];
        for (s, x, y, tolerance) in cases {
            for eta in [0., 0.4, 1.3, 2.5] {
                let error = step_error(s, x, y, eta);
                assert_approx_eq!(error, 0., tolerance, "s = {s}, x = {x}, y = {y}, eta = {eta}");
            }
        }

        // long steps from x >= 20, general branches: (x, y, eta)
        let growing = [
            (21., 2., 0.),
            (25., 5., 0.),
            (40., 20., 0.),
            (20., 30., PI / 2.),
            (20., 40., 1.3),
        ];
        for (x, y, eta) in growing {
            let error = step_error(1., x, y, eta);
            assert_approx_eq!(error, 0., 1e-12, "x = {x}, y = {y}, eta = {eta}");
        }
    }

    #[test]
    fn test_single_channel_boundary() {
        let vanishing = BoundaryCondition::VanishingWkb;
        let set = BoundaryCondition::Set {
            value: 2.,
            derivative: 3.,
        };
        let cases = [
            (vanishing, -4., Direction::Outwards, (1., 2.)),
            (vanishing, -4., Direction::Inwards, (1., -2.)),
            (vanishing, 4., Direction::Outwards, (1., 0.)),
            (vanishing, 4., Direction::Inwards, (1., 0.)),
            (set, -4., Direction::Inwards, (2., 3.)),
        ];

        for (condition, w, direction, (value, derivative)) in cases {
            let boundary = condition.single_channel_boundary(1.5, direction, &FuncW(|_| w));
            let case = format!("{condition:?}, w = {w}, {direction:?}");
            assert_eq!(boundary.r_start, 1.5, "{case}");
            assert_eq!(boundary.value, value, "{case}");
            assert_eq!(boundary.derivative, derivative, "{case}");
        }
    }
}
