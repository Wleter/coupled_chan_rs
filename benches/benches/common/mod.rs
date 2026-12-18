//! Potential, boundary and step strategies shared by the propagator benchmarks.

use cc_propagator::step_strategy::{
    ConstRefStepStrat,
    LinearRefStepStrat,
};
use cc_propagator::{
    Boundary,
    Direction,
    Propagator,
    Repr,
};
use diol::prelude::*;

/// Start of the propagation, in the classically forbidden region of [`LennardJones`].
pub const R_START: f64 = 0.8;

/// Measures the creation of a propagator and its propagation to `r_end`.
pub fn bench_propagation<R: Repr, P: Propagator<R>>(bencher: Bencher, r_end: f64, propagator: impl Fn() -> P) {
    bencher.bench(|| {
        let mut propagator = propagator();

        black_box(propagator.propagate_to(r_end));
    });
}

/// Outward propagation of a solution growing in the forbidden region, with the `identity` as its
/// value and about its WKB log-derivative.
pub fn boundary<T>(identity: T) -> Boundary<T>
where
    T: Clone,
    f64: std::ops::Mul<T, Output = T>,
{
    Boundary {
        r_start: R_START,
        direction: Direction::Outwards,
        derivative: 120. * identity.clone(),
        value: identity,
    }
}

pub fn local_wavelength_step(wave_ratio: f64) -> ConstRefStepStrat {
    ConstRefStepStrat::LocalWavelength {
        dr_min: 1e-4,
        dr_max: 1.,
        wave_ratio,
    }
}

pub fn error_estimated_step(tolerance: f64) -> LinearRefStepStrat {
    LinearRefStepStrat::ErrorEstimated {
        tolerance,
        change_power: 3.,
        dr_min: 1e-4,
        dr_max: 1.,
        damp_towards_origin: true,
    }
}

/// `W = energy - depth (r^-12 - 2 r^-6)`, in units of the equilibrium distance. It is cheap, so
/// that the propagators dominate the measured time.
pub struct LennardJones {
    energy: f64,
    depth: f64,
}

impl LennardJones {
    /// A well with about 10 bound states. The parameters are hidden from the optimiser.
    pub fn new() -> Self {
        Self {
            energy: black_box(20.),
            depth: black_box(2000.),
        }
    }

    pub fn w(&self, r: f64) -> f64 {
        let r_6 = r.powi(-6);

        self.energy - self.depth * r_6 * (r_6 - 2.)
    }
}
