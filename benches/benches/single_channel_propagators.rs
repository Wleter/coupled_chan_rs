//! Single-channel propagators in a Lennard-Jones potential, from the classically forbidden region
//! at short range outwards.
//!
//! The groups with fixed steps measure the cost of a step, the ones with adaptive steps a whole
//! propagation, which depends also on the number of steps chosen by the step strategy.

use cc_propagator::single_channel::WFunction;
use cc_propagator::single_channel::airy::AiryLogDerivative;
use cc_propagator::single_channel::log_derivative::LogDerivative;
use cc_propagator::single_channel::numerov::RatioNumerov;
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

const R_START: f64 = 0.8;

/// End of the propagation with fixed steps, at which `W` is close to its asymptotic value.
const R_END_FIXED: f64 = 10.8;
/// Numbers of fixed steps, of length 0.01 and 0.001.
const STEPS: [u32; 2] = [1_000, 10_000];

const R_END_ADAPTIVE: f64 = 100.;
const WAVE_RATIOS: [f64; 2] = [100., 500.];
const TOLERANCES: [f64; 2] = [1e-5, 1e-8];

fn main() -> eyre::Result<()> {
    let bench = Bench::new(Config::from_args()?);

    bench.register_many(
        "single channel, number of fixed steps",
        list![
            numerov_fixed.with_name("numerov"),
            log_derivative_fixed.with_name("log derivative"),
            airy_fixed.with_name("airy"),
        ],
        STEPS,
    );
    bench.register_many(
        "single channel, wave ratio of adaptive steps",
        list![
            numerov_adaptive.with_name("numerov"),
            log_derivative_adaptive.with_name("log derivative"),
        ],
        WAVE_RATIOS,
    );
    bench.register(
        "single channel, tolerance of adaptive steps",
        airy_adaptive.with_name("airy"),
        TOLERANCES,
    );

    bench.run()?;
    Ok(())
}

fn numerov_fixed(bencher: Bencher, steps: u32) {
    let (w, step) = (LennardJones::new(), ConstRefStepStrat::Fixed { dr: fixed_step(steps) });

    bench_propagation(bencher, R_END_FIXED, || RatioNumerov::new(&w, step.clone(), boundary()));
}

fn log_derivative_fixed(bencher: Bencher, steps: u32) {
    let (w, step) = (LennardJones::new(), ConstRefStepStrat::Fixed { dr: fixed_step(steps) });

    bench_propagation(bencher, R_END_FIXED, || LogDerivative::new(&w, step.clone(), boundary()));
}

fn airy_fixed(bencher: Bencher, steps: u32) {
    let (w, step) = (LennardJones::new(), LinearRefStepStrat::Fixed { dr: fixed_step(steps) });

    bench_propagation(bencher, R_END_FIXED, || AiryLogDerivative::new(&w, step.clone(), boundary()));
}

fn numerov_adaptive(bencher: Bencher, wave_ratio: f64) {
    let (w, step) = (LennardJones::new(), local_wavelength_step(wave_ratio));

    bench_propagation(bencher, R_END_ADAPTIVE, || RatioNumerov::new(&w, step.clone(), boundary()));
}

fn log_derivative_adaptive(bencher: Bencher, wave_ratio: f64) {
    let (w, step) = (LennardJones::new(), local_wavelength_step(wave_ratio));

    bench_propagation(bencher, R_END_ADAPTIVE, || LogDerivative::new(&w, step.clone(), boundary()));
}

fn airy_adaptive(bencher: Bencher, tolerance: f64) {
    let w = LennardJones::new();
    let step = LinearRefStepStrat::ErrorEstimated {
        tolerance,
        change_power: 3.,
        dr_min: 1e-4,
        dr_max: 1.,
    };

    bench_propagation(bencher, R_END_ADAPTIVE, || {
        AiryLogDerivative::new(&w, step.clone(), boundary())
    });
}

/// Measures the creation of a propagator and its propagation to `r_end`.
fn bench_propagation<R: Repr, P: Propagator<R>>(bencher: Bencher, r_end: f64, propagator: impl Fn() -> P) {
    bencher.bench(|| {
        let mut propagator = propagator();

        black_box(propagator.propagate_to(r_end));
    });
}

fn fixed_step(steps: u32) -> f64 {
    (R_END_FIXED - R_START) / steps as f64
}

fn local_wavelength_step(wave_ratio: f64) -> ConstRefStepStrat {
    ConstRefStepStrat::LocalWavelength {
        dr_min: 1e-4,
        dr_max: 1.,
        wave_ratio,
    }
}

/// Solution growing outwards in the forbidden region, with about its WKB log-derivative.
fn boundary() -> Boundary<f64> {
    Boundary {
        r_start: R_START,
        direction: Direction::Outwards,
        value: 1.,
        derivative: 120.,
    }
}

/// `W = energy - depth (r^-12 - 2 r^-6)`, in units of the equilibrium distance. It is cheap, so
/// that the propagators dominate the measured time.
struct LennardJones {
    energy: f64,
    depth: f64,
}

impl LennardJones {
    /// A well with about 10 bound states. The parameters are hidden from the optimiser.
    fn new() -> Self {
        Self {
            energy: black_box(20.),
            depth: black_box(2000.),
        }
    }
}

impl WFunction for LennardJones {
    fn value(&self, r: f64) -> f64 {
        let r_6 = r.powi(-6);

        self.energy - self.depth * r_6 * (r_6 - 2.)
    }
}
