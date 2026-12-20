use cc_propagator::{
    Boundary,
    Direction,
    WaveStorage,
};

use super::{
    BoundRegion,
    Mismatch,
    WaveFunction,
};
use crate::{
    SingleChanLogDerivPropagator,
    WFunction,
};

/// A source of single-channel log-derivative propagators, such as a choice of method and step
/// strategy.
pub trait PropagatorFactory {
    /// Returns a propagator through `w` that starts from `boundary`.
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: Boundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a>;
}

/// The single-channel matching result at one value of the search parameter.
///
/// The value is the difference `Y_out - Y_in` of the log-derivatives of the outward and inward
/// solutions at the matching radius. Between its poles it falls with the energy and crosses zero at
/// each bound state, and every pole is a node of one of the solutions. So the node count is the
/// number of nodes of both solutions, plus one when the value is negative: the last state below
/// then lies after the last pole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingleChanMismatch {
    propagated_nodes: u64,
    value: f64,
}

impl SingleChanMismatch {
    /// Returns `Y_out - Y_in` at the matching radius.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Returns the number of nodes of the outward and inward solutions together.
    pub fn propagated_nodes(&self) -> u64 {
        self.propagated_nodes
    }
}

impl Mismatch for SingleChanMismatch {
    fn nodes(&self) -> u64 {
        self.propagated_nodes + u64::from(self.value < 0.)
    }

    /// Returns the value if the propagated solutions have `target` nodes, where it changes sign at
    /// the state with `target` nodes.
    fn root_value(&self, target: u64) -> Option<f64> {
        (self.propagated_nodes == target).then_some(self.value)
    }
}

/// A single-channel bound-state calculation at a fixed `W`: the region and the propagators used
/// outwards and inwards.
#[derive(Clone, Debug)]
pub struct BoundSetup<P> {
    region: BoundRegion,
    outwards: P,
    inwards: P,
}

impl<P> BoundSetup<P> {
    /// Creates the setup propagating with `outwards` from `r_min` and with `inwards` from `r_max`.
    pub fn new(region: BoundRegion, outwards: P, inwards: P) -> Self {
        Self {
            region,
            outwards,
            inwards,
        }
    }

    /// Returns the region.
    pub fn region(&self) -> &BoundRegion {
        &self.region
    }
}

impl<P: PropagatorFactory> BoundSetup<P> {
    /// Returns the matching result for `w`, which depends on the search parameter.
    pub fn mismatch(&self, w: &impl WFunction) -> SingleChanMismatch {
        self.propagate(w, None)
    }

    /// Returns the wave function for `w`, normalised with [`WaveFunction::normalized`].
    ///
    /// Both halves are scaled to 1 at the matching radius, so the wave function is continuous and
    /// positive there; its derivative is continuous only where the mismatch vanishes, at a bound
    /// state. The radii are the step ends of the propagators, without `r_min` and `r_max`.
    pub fn wave_function(&self, w: &impl WFunction) -> WaveFunction<f64> {
        let mut outward = WaveStorage::default();
        let mut inward = WaveStorage::default();
        self.propagate(w, Some([&mut outward, &mut inward]));

        WaveFunction::join_at_match(outward.reconstruct(1., true), inward.reconstruct(1., true)).normalized()
    }

    /// Propagates outwards and inwards to the matching radius, recording the steps in `watchers`
    /// (outward, inward) if given.
    fn propagate<'a, W: WFunction>(&self, w: &'a W, watchers: Option<[&'a mut WaveStorage<f64>; 2]>) -> SingleChanMismatch {
        let region = &self.region;
        let boundary_out = region.inner().single_channel_boundary(region.r_min(), Direction::Outwards, w);
        let boundary_in = region.outer().single_channel_boundary(region.r_max(), Direction::Inwards, w);

        let mut outward = self.outwards.propagator(boundary_out, w);
        let mut inward = self.inwards.propagator(boundary_in, w);
        if let Some([watcher_out, watcher_in]) = watchers {
            outward.insert_watcher(watcher_out);
            inward.insert_watcher(watcher_in);
        }

        let log_deriv_out = outward.propagate_to(region.r_match()).sol.0;
        let log_deriv_in = inward.propagate_to(region.r_match()).sol.0;

        SingleChanMismatch {
            propagated_nodes: outward.nodes().0 + inward.nodes().0,
            value: log_deriv_out - log_deriv_in,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::f64::consts::PI;

    use cc_math_utils::assert_approx_eq;
    use cc_propagator::BoundaryCondition;
    use cc_propagator::single_channel::log_derivative::LogDerivative;
    use cc_propagator::step_strategy::ConstRefStepStrat;

    use super::*;
    use crate::bound::{
        BoundSearch,
        BoundState,
        SearchMethod,
    };
    use crate::interaction::CollisionWFunction;
    use crate::interaction::func_potential::FuncPotential;

    const MASS: f64 = 1.;
    const DEPTH: f64 = 10.;
    const A: f64 = 1.;
    const R_E: f64 = 5.;
    const DR: f64 = 0.01;

    /// The Morse potential `D (1 - e^(-a (r - r_e)))^2 - D`, which vanishes at large `r`.
    fn morse(r: f64) -> f64 {
        DEPTH * (1. - (-A * (r - R_E)).exp()).powi(2) - DEPTH
    }

    /// The Morse parameter `lambda = sqrt(2 m D) / a`; the potential holds the levels
    /// `n < lambda - 1/2`, here `n = 0..=3`.
    fn lambda() -> f64 {
        (2. * MASS * DEPTH).sqrt() / A
    }

    /// The Morse levels `-a^2 / (2 m) (lambda - n - 1/2)^2` on the whole real line (Morse, Phys.
    /// Rev. 34, 57 (1929)). At `r <= 0` the potential exceeds `2e5`, so the half line `r > 0`
    /// changes them by far less than the propagation error.
    fn morse_level(n: u64) -> f64 {
        -A * A / (2. * MASS) * (lambda() - n as f64 - 0.5).powi(2)
    }

    type MorseW = CollisionWFunction<FuncPotential<fn(f64) -> f64>>;

    fn w(energy: f64) -> MorseW {
        CollisionWFunction::new(FuncPotential::new_unknown(morse as fn(f64) -> f64), MASS, energy, 0)
    }

    struct Johnson(ConstRefStepStrat);

    impl PropagatorFactory for Johnson {
        fn propagator<'a, W: WFunction>(
            &self,
            boundary: Boundary<f64>,
            w: &'a W,
        ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> {
            Box::new(LogDerivative::new(w, self.0.clone(), boundary))
        }
    }

    fn setup(dr: f64) -> BoundSetup<Johnson> {
        let step = || Johnson(ConstRefStepStrat::Fixed { dr });
        BoundSetup::new(BoundRegion::new(1., R_E, 30.).unwrap(), step(), step())
    }

    /// Returns the states found in energy and the number of mismatch evaluations.
    fn morse_states(setup: &BoundSetup<Johnson>, method: SearchMethod) -> (Vec<BoundState>, u32) {
        let evaluations = Cell::new(0);
        let search = BoundSearch::new([-9.9, -0.1], 1e-12).unwrap().with_method(method);
        let states = search
            .find(|energy| {
                evaluations.set(evaluations.get() + 1);
                setup.mismatch(&w(energy))
            })
            .collect::<Result<_, _>>()
            .unwrap();

        (states, evaluations.get())
    }

    /// The Johnson log-derivative error falls as `dr^4`: at `dr = 0.01` the levels are off by at
    /// most `2.6e-9` and the errors at `dr = 0.02` are 15 to 17 times larger, so the search
    /// converges to the analytic levels.
    #[test]
    fn test_morse_levels() {
        let (states, _) = morse_states(&setup(DR), SearchMethod::default());
        let (coarse, _) = morse_states(&setup(2. * DR), SearchMethod::default());

        assert_eq!(states.iter().map(|s| s.nodes).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(coarse.iter().map(|s| s.nodes).collect::<Vec<_>>(), [0, 1, 2, 3]);
        for (state, coarse) in states.iter().zip(&coarse) {
            let error = state.parameter - morse_level(state.nodes);
            assert_approx_eq!(state.parameter, morse_level(state.nodes), 1e-8, "n = {}", state.nodes);

            let ratio = (coarse.parameter - morse_level(coarse.nodes)) / error;
            assert!((12. ..20.).contains(&ratio), "n = {}, ratio = {ratio}", state.nodes);
        }
    }

    /// Both methods locate the states to the search tolerance `1e-12` (Brent's method within about
    /// the tolerance, bisection within half of it). Brent's method needs fewer evaluations (37
    /// against 172), so it does run: bisection alone would also meet the tolerance.
    #[test]
    fn test_morse_brent_bisection() {
        let setup = setup(DR);
        let (brent, brent_evaluations) = morse_states(&setup, SearchMethod::default());
        let (bisection, bisection_evaluations) = morse_states(&setup, SearchMethod::Bisection);

        assert_eq!(brent.len(), bisection.len());
        for (brent, bisection) in brent.iter().zip(&bisection) {
            assert_eq!(brent.nodes, bisection.nodes);
            assert!((brent.parameter - bisection.parameter).abs() < 2e-12, "n = {}", brent.nodes);
        }
        assert!(
            2 * brent_evaluations < bisection_evaluations,
            "{brent_evaluations} vs {bisection_evaluations}"
        );
    }

    /// The state with `n` nodes has `n` sign changes, and the ground state matches the analytic
    /// `z^(lambda - 1/2) e^(-z / 2)`, `z = 2 lambda e^(-a (r - r_e))` (Morse, Phys. Rev. 34, 57
    /// (1929)), normalised on the same grid, to `2.4e-9`.
    #[test]
    fn test_morse_wave_function() {
        let setup = setup(DR);
        let (states, _) = morse_states(&setup, SearchMethod::default());

        for state in &states {
            let wave = setup.wave_function(&w(state.parameter));
            assert_approx_eq!(wave.integral(|v| v * v), 1., 1e-14);

            let sign_changes = wave.values.windows(2).filter(|v| (v[0] < 0.) != (v[1] < 0.)).count();
            assert_eq!(sign_changes as u64, state.nodes);
        }

        let wave = setup.wave_function(&w(states[0].parameter));
        let analytic = |r: f64| {
            let z = 2. * lambda() * (-A * (r - R_E)).exp();
            z.powf(lambda() - 0.5) * (-z / 2.).exp()
        };
        let reference = WaveFunction {
            distances: wave.distances.clone(),
            values: wave.distances.iter().map(|&r| analytic(r)).collect(),
        }
        .normalized();

        let error = wave
            .values
            .iter()
            .zip(&reference.values)
            .map(|(v, v_ref)| (v - v_ref).abs())
            .fold(0., f64::max);
        assert!(error < 1e-8, "error = {error}");
    }

    /// A box `0 < r < pi` with `V = 0`, a zero value at `r_min` and a zero derivative at `r_max`:
    /// the states are `sin((n + 1/2) r)` at `E = (n + 1/2)^2 / (2 m)`. The wave functions are not
    /// symmetric under exchanging the ends, so they also check which end gets which condition.
    /// The zero value is at `r_min` because the inward propagators count a zero at their start as
    /// a node (PROP-18). In a constant `W` the log-derivative steps are exact, so the errors are
    /// rounding errors (at most `6e-15` relative for the levels, `1.1e-14` for the wave functions).
    #[test]
    fn test_box_set_boundaries() {
        let region = BoundRegion::new(0., 1., PI).unwrap().with_boundaries(
            BoundaryCondition::Set {
                value: 0.,
                derivative: 1.,
            },
            BoundaryCondition::Set {
                value: 1.,
                derivative: 0.,
            },
        );
        let step = || Johnson(ConstRefStepStrat::Fixed { dr: DR });
        let setup = BoundSetup::new(region, step(), step());
        let w = |energy: f64| ConstW(2. * MASS * energy);

        let search = BoundSearch::new([0.01, 13.], 1e-12).unwrap();
        let states: Vec<_> = search
            .find(|energy| setup.mismatch(&w(energy)))
            .collect::<Result<_, _>>()
            .unwrap();

        assert_eq!(states.iter().map(|s| s.nodes).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        for state in &states {
            let k = state.nodes as f64 + 0.5;
            assert_approx_eq!(state.parameter, k * k / (2. * MASS), 1e-13, "n = {}", state.nodes);

            let wave = setup.wave_function(&w(state.parameter));
            let reference = WaveFunction {
                distances: wave.distances.clone(),
                values: wave.distances.iter().map(|r| (k * r).sin()).collect(),
            }
            .normalized();
            // the wave function is positive at `r_match`, the reference near `r_min`
            let sign = (wave.values[0] * reference.values[0]).signum();
            let error = wave
                .values
                .iter()
                .zip(&reference.values)
                .map(|(v, v_ref)| (v - sign * v_ref).abs())
                .fold(0., f64::max);
            assert!(error < 1e-13, "n = {}, error = {error}", state.nodes);
        }
    }

    struct ConstW(f64);

    impl WFunction for ConstW {
        fn value(&self, _r: f64) -> f64 {
            self.0
        }
    }
}
