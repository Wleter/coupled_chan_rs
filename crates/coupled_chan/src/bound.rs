//! Multi-channel bound states.
//!
//! The search, the region and the wave function are shared with single-channel problems and
//! re-exported from [`single_chan::bound`]; this module adds the multi-channel matching: a
//! [`BoundSetup`] with multi-channel propagation methods ([`LogDerivMethod`]), whose
//! [`MultiChanMismatch`] holds the eigenvalues of the matching matrix. All quantities are in the
//! units of `W` (atomic units in practice).

use cc_propagator::multi_channel::{
    LogDerivMethod,
    Matrix,
    WMatrix,
};
use cc_propagator::{
    Direction,
    WaveStorage,
};
use faer::Side;
pub use single_chan::bound::{
    BoundRegion,
    BoundSearch,
    BoundSearchError,
    BoundState,
    BoundStates,
    InvalidRegion,
    Mismatch,
    NodeRange,
    SearchMethod,
    StateOrder,
    WaveFunction,
};

/// The multi-channel matching result at one value of the search parameter.
///
/// The matching matrix is the difference `Y_out - Y_in` of the log-derivative matrices of the
/// outward and inward solutions at the matching radius; its eigenvalues are kept in ascending
/// order. Each eigenvalue behaves like the single-channel mismatch
/// ([`single_chan::bound::SingleChanMismatch`]): between poles it falls with the energy and
/// crosses zero at a bound state. So the node count is the number of nodes of both solutions plus
/// the number of negative eigenvalues, and the state with `t` nodes is the root of the eigenvalue
/// with index `t - propagated_nodes`.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiChanMismatch {
    propagated_nodes: u64,
    eigenvalues: Vec<f64>,
}

impl MultiChanMismatch {
    /// Returns the eigenvalues of the matching matrix in ascending order.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Returns the number of nodes of the outward and inward solutions together.
    pub fn propagated_nodes(&self) -> u64 {
        self.propagated_nodes
    }

    /// Returns the index of the eigenvalue whose root is the state with `target` nodes, if there is
    /// such an eigenvalue.
    fn eigen_index(&self, target: u64) -> Option<usize> {
        let index = usize::try_from(target.checked_sub(self.propagated_nodes)?).ok()?;

        (index < self.eigenvalues.len()).then_some(index)
    }
}

impl Mismatch for MultiChanMismatch {
    fn nodes(&self) -> u64 {
        self.propagated_nodes + self.eigenvalues.iter().filter(|&&x| x < 0.).count() as u64
    }

    /// Returns the eigenvalue with index `target - propagated_nodes`, or `None` if the propagated
    /// solutions have more than `target` nodes or the index exceeds the number of channels.
    fn root_value(&self, target: u64) -> Option<f64> {
        self.eigen_index(target).map(|i| self.eigenvalues[i])
    }
}

/// A multi-channel bound-state calculation at a fixed `W`: the region and the propagators used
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

impl<P: LogDerivMethod> BoundSetup<P> {
    /// Returns the matching result for `w`, which depends on the search parameter.
    ///
    /// # Panics
    ///
    /// Panics if the eigendecomposition of `W` at a start radius (for a
    /// [`VanishingWkb`](cc_propagator::BoundaryCondition::VanishingWkb) condition) or of the
    /// matching matrix fails.
    pub fn mismatch(&self, w: &impl WMatrix<f64>) -> MultiChanMismatch {
        let (matching, propagated_nodes) = self.propagate(w, None);
        let eigenvalues = matching
            .self_adjoint_eigenvalues(Side::Lower)
            .expect("could not diagonalise the matching matrix");

        MultiChanMismatch {
            propagated_nodes,
            eigenvalues,
        }
    }

    /// Returns the wave function of the state with `target` nodes for `w`, normalised with
    /// [`WaveFunction::normalized`], or `None` if the matching result for `w` has no eigenvalue for
    /// that state (see [`Mismatch::root_value`]).
    ///
    /// Both halves start at the matching radius from the eigenvector of that eigenvalue, so the
    /// wave function is continuous there; its derivative is continuous only where the eigenvalue
    /// vanishes, at the bound state. The overall sign is arbitrary. The radii are the step ends of
    /// the propagators, without `r_min` and `r_max`.
    ///
    /// # Panics
    ///
    /// Panics if an eigendecomposition fails, as for [`Self::mismatch`].
    pub fn wave_function(&self, w: &impl WMatrix<f64>, target: u64) -> Option<WaveFunction<Vec<f64>>> {
        let mut outward = WaveStorage::default();
        let mut inward = WaveStorage::default();
        let (matching, propagated_nodes) = self.propagate(w, Some([&mut outward, &mut inward]));

        let eigen = matching
            .self_adjoint_eigen(Side::Lower)
            .expect("could not diagonalise the matching matrix");
        let mismatch = MultiChanMismatch {
            propagated_nodes,
            eigenvalues: eigen.S().column_vector().iter().copied().collect(),
        };
        let start = eigen.U().col(mismatch.eigen_index(target)?);

        let wave = WaveFunction::join_at_match(outward.reconstruct(start, true), inward.reconstruct(start, true));
        Some(wave.normalized())
    }

    /// Propagates outwards and inwards to the matching radius, recording the steps in `watchers`
    /// (outward, inward) if given; returns the matching matrix and the propagated node count.
    fn propagate<'a, W: WMatrix<f64>>(&self, w: &'a W, watchers: Option<[&'a mut WaveStorage<Matrix>; 2]>) -> (Matrix, u64) {
        let region = &self.region;
        let boundary_out = region.inner().multi_channel_boundary(region.r_min(), Direction::Outwards, w);
        let boundary_in = region.outer().multi_channel_boundary(region.r_max(), Direction::Inwards, w);

        let mut outward = self.outwards.propagator(boundary_out, w);
        let mut inward = self.inwards.propagator(boundary_in, w);
        if let Some([watcher_out, watcher_in]) = watchers {
            outward.insert_watcher(watcher_out);
            inward.insert_watcher(watcher_in);
        }

        let log_deriv_out = &outward.propagate_to(region.r_match()).sol.0;
        let log_deriv_in = &inward.propagate_to(region.r_match()).sol.0;
        let matching = log_deriv_out - log_deriv_in;

        (matching, outward.nodes().0 + inward.nodes().0)
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use cc_propagator::Boundary;
    use cc_propagator::multi_channel::LogDerivativePropagator;
    use cc_propagator::multi_channel::diabatic_log_derivative::JohnsonLogDerivative;
    use cc_propagator::step_strategy::ConstRefStepStrat;

    use super::*;

    const MASS: f64 = 1.;
    const DEPTH: f64 = 10.;
    const A: f64 = 1.;
    const R_E: f64 = 5.;
    const SHIFT: f64 = 3.;
    const DR: f64 = 0.01;
    const RANGE: [f64; 2] = [-9.9, -0.1];

    /// The Morse potential `D (1 - e^(-a (r - r_e)))^2 - D`.
    fn morse(r: f64) -> f64 {
        DEPTH * (1. - (-A * (r - R_E)).exp()).powi(2) - DEPTH
    }

    /// The Morse levels `-a^2 / (2 m) (lambda - n - 1/2)^2`, `lambda = sqrt(2 m D) / a`, for
    /// `n < lambda - 1/2` (Morse, Phys. Rev. 34, 57 (1929)).
    fn morse_levels() -> Vec<f64> {
        let lambda = (2. * MASS * DEPTH).sqrt() / A;
        (0..)
            .map(|n| lambda - n as f64 - 0.5)
            .take_while(|&x| x > 0.)
            .map(|x| -A * A / (2. * MASS) * x * x)
            .collect()
    }

    /// The Morse levels of both channels in `RANGE`, in ascending order, with the channel (0 or 1).
    fn reference_levels() -> Vec<(f64, usize)> {
        let mut levels: Vec<_> = morse_levels()
            .into_iter()
            .flat_map(|e| [(e, 0), (e + SHIFT, 1)])
            .filter(|(e, _)| (RANGE[0]..RANGE[1]).contains(e))
            .collect();
        levels.sort_by(|a, b| a.0.total_cmp(&b.0));

        levels
    }

    /// Two Morse channels, the second shifted up by `SHIFT`, in a basis rotated by `angle`:
    /// `W = U diag(w_1, w_2) U^T` with `U = [[cos, -sin], [sin, cos]]`. The rotation is constant,
    /// so the bound states are those of the separate channels, with the wave function
    /// `U (psi, 0)` or `U (0, psi)`; for a nonzero angle the channels are coupled by
    /// `cos sin (w_1 - w_2)`.
    struct TwoMorse {
        energy: f64,
        angle: f64,
    }

    impl WMatrix<f64> for TwoMorse {
        fn size(&self) -> usize {
            2
        }

        fn value_inplace(&self, r: f64, value: &mut Matrix) {
            let w_1 = 2. * MASS * (self.energy - morse(r));
            let w_2 = 2. * MASS * (self.energy - morse(r) - SHIFT);
            let (sin, cos) = self.angle.sin_cos();

            value[(0, 0)] = cos * cos * w_1 + sin * sin * w_2;
            value[(1, 1)] = sin * sin * w_1 + cos * cos * w_2;
            value[(0, 1)] = cos * sin * (w_1 - w_2);
            value[(1, 0)] = value[(0, 1)];
        }
    }

    struct Johnson(ConstRefStepStrat);

    impl LogDerivMethod for Johnson {
        fn propagator<'a, W: WMatrix<f64>>(
            &self,
            boundary: Boundary<Matrix>,
            w: &'a W,
        ) -> Box<dyn LogDerivativePropagator<'a> + 'a> {
            Box::new(JohnsonLogDerivative::new(w, self.0.clone(), boundary))
        }
    }

    fn setup() -> BoundSetup<Johnson> {
        let step = || Johnson(ConstRefStepStrat::Fixed { dr: DR });
        BoundSetup::new(BoundRegion::new(2.5, R_E, 20.).unwrap(), step(), step())
    }

    fn states(setup: &BoundSetup<Johnson>, angle: f64) -> Vec<BoundState> {
        BoundSearch::new(RANGE, 1e-12)
            .unwrap()
            .find(|energy| setup.mismatch(&TwoMorse { energy, angle }))
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// The coupled channels hold the Morse levels of both separate channels, interleaved, and the
    /// wave function of each lies along the rotated channel vector.
    ///
    /// The Johnson steps of `dr = 0.01` give relative level errors up to `5.2e-9` (for the
    /// shallowest level), falling as `dr^4` (12 to 18 times larger at `dr = 0.02`). The Johnson
    /// method commutes with a constant rotation, so the occupations are exact to rounding (`<
    /// 4e-15`).
    #[test]
    fn test_two_channel_states() {
        let setup = setup();
        let angle: f64 = 0.3;
        let (sin, cos) = angle.sin_cos();
        let reference = reference_levels();
        let states = states(&setup, angle);

        let nodes: Vec<u64> = (0..reference.len() as u64).collect();
        assert_eq!(states.iter().map(|s| s.nodes).collect::<Vec<_>>(), nodes);
        for (state, &(level, channel)) in states.iter().zip(&reference) {
            assert_approx_eq!(state.parameter, level, 1.5e-8, "n = {}", state.nodes);

            let w = TwoMorse {
                energy: state.parameter,
                angle,
            };
            let occupations = setup.wave_function(&w, state.nodes).unwrap().occupations();
            let expected = if channel == 0 {
                [cos * cos, sin * sin]
            } else {
                [sin * sin, cos * cos]
            };
            assert_approx_eq!(iter => occupations, expected, 1e-13, "n = {}", state.nodes);
        }
    }

    /// The matching matrix of the rotated channels is `U (Y_out - Y_in) U^T`, with the eigenvalues
    /// of the separate channels (equal to rounding, `~1e-14` relative). At `E = -6` one channel
    /// has a state below, at `E = -3` both.
    #[test]
    fn test_mismatch_rotation() {
        let setup = setup();
        for energy in [-6., -3.] {
            let uncoupled = setup.mismatch(&TwoMorse { energy, angle: 0. });
            let rotated = setup.mismatch(&TwoMorse { energy, angle: 0.3 });

            assert_eq!(rotated.propagated_nodes(), uncoupled.propagated_nodes(), "energy = {energy}");
            assert_approx_eq!(iter => rotated.eigenvalues(), uncoupled.eigenvalues(), 1e-13, "energy = {energy}");
        }
    }

    #[test]
    fn test_multi_chan_mismatch() {
        let mismatch = MultiChanMismatch {
            propagated_nodes: 3,
            eigenvalues: vec![-2., -0.5, 1.],
        };

        assert_eq!(mismatch.nodes(), 5);
        assert_eq!(mismatch.root_value(2), None);
        assert_eq!(mismatch.root_value(3), Some(-2.));
        assert_eq!(mismatch.root_value(4), Some(-0.5));
        assert_eq!(mismatch.root_value(5), Some(1.));
        assert_eq!(mismatch.root_value(6), None);
    }
}
