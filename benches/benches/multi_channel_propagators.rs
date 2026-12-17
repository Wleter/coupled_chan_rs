//! Multi-channel propagators for different numbers of channels, in coupled Lennard-Jones potentials
//! from the classically forbidden region at short range outwards.
//!
//! The group with fixed steps measures the cost of a step, the one with adaptive steps a whole
//! propagation, which depends also on the number of steps chosen by the step strategy.

mod common;

use cc_propagator::multi_channel::airy::AiryLogDerivative;
use cc_propagator::multi_channel::diabatic_log_derivative::{
    JohnsonLogDerivative,
    ManolopoulosLogDerivative,
};
use cc_propagator::multi_channel::numerov::RatioNumerov;
use cc_propagator::multi_channel::quasiadiabatic_log_derivative::QuasiAdiabaticLogDerivative;
use cc_propagator::multi_channel::{
    Matrix,
    WMatrix,
};
use cc_propagator::step_strategy::{
    ConstRefStepStrat,
    LinearRefStepStrat,
};
use common::{
    LennardJones,
    R_START,
    bench_propagation,
    boundary,
    error_estimated_step,
    local_wavelength_step,
};
use diol::prelude::*;
use faer::Par;

const CHANNELS_FIXED: [usize; 4] = [2, 10, 50, 100];
const STEPS: u32 = 200;
const DR: f64 = 0.01;

const CHANNELS_ADAPTIVE: [usize; 3] = [2, 10, 50];
const R_END_ADAPTIVE: f64 = 20.;
const WAVE_RATIO: f64 = 100.;
const TOLERANCE: f64 = 1e-5;

fn main() -> eyre::Result<()> {
    // The steps are sequential, but the constructors use the global parallelism. Its threads would
    // dominate the time and the noise for a short propagation.
    faer::set_global_parallelism(Par::Seq);

    let bench = Bench::new(Config::from_args()?);

    let r_end = R_START + STEPS as f64 * DR;
    let const_ref = ConstRefStepStrat::Fixed { dr: DR };
    let linear_ref = LinearRefStepStrat::Fixed { dr: DR };
    bench.register_many(
        &format!("multi channel, {STEPS} fixed steps"),
        list![
            numerov(const_ref.clone(), r_end).with_name("numerov"),
            johnson(const_ref.clone(), r_end).with_name("johnson"),
            manolopoulos(const_ref.clone(), r_end).with_name("manolopoulos"),
            quasi_adiabatic(const_ref, r_end).with_name("quasi-adiabatic"),
            airy(linear_ref, r_end).with_name("airy"),
        ],
        CHANNELS_FIXED,
    );

    let const_ref = local_wavelength_step(WAVE_RATIO);
    let linear_ref = error_estimated_step(TOLERANCE);
    bench.register_many(
        "multi channel, adaptive steps",
        list![
            numerov(const_ref.clone(), R_END_ADAPTIVE).with_name("numerov"),
            johnson(const_ref.clone(), R_END_ADAPTIVE).with_name("johnson"),
            manolopoulos(const_ref.clone(), R_END_ADAPTIVE).with_name("manolopoulos"),
            quasi_adiabatic(const_ref, R_END_ADAPTIVE).with_name("quasi-adiabatic"),
            airy(linear_ref, R_END_ADAPTIVE).with_name("airy"),
        ],
        CHANNELS_ADAPTIVE,
    );

    bench.run()?;
    Ok(())
}

// Benchmarks of a propagation to `r_end` with the given step strategy, as functions of the number
// of channels.

fn numerov(step: ConstRefStepStrat, r_end: f64) -> impl FnMut(Bencher, usize) {
    move |bencher, channels| {
        let (w, id) = (CoupledLennardJones::new(channels), Matrix::identity(channels, channels));

        bench_propagation(bencher, r_end, || RatioNumerov::new(&w, step.clone(), boundary(id.clone())));
    }
}

fn johnson(step: ConstRefStepStrat, r_end: f64) -> impl FnMut(Bencher, usize) {
    move |bencher, channels| {
        let (w, id) = (CoupledLennardJones::new(channels), Matrix::identity(channels, channels));

        bench_propagation(bencher, r_end, || {
            JohnsonLogDerivative::new(&w, step.clone(), boundary(id.clone()))
        });
    }
}

fn manolopoulos(step: ConstRefStepStrat, r_end: f64) -> impl FnMut(Bencher, usize) {
    move |bencher, channels| {
        let (w, id) = (CoupledLennardJones::new(channels), Matrix::identity(channels, channels));

        bench_propagation(bencher, r_end, || {
            ManolopoulosLogDerivative::new(&w, step.clone(), boundary(id.clone()))
        });
    }
}

fn quasi_adiabatic(step: ConstRefStepStrat, r_end: f64) -> impl FnMut(Bencher, usize) {
    move |bencher, channels| {
        let (w, id) = (CoupledLennardJones::new(channels), Matrix::identity(channels, channels));

        bench_propagation(bencher, r_end, || {
            QuasiAdiabaticLogDerivative::new(&w, step.clone(), boundary(id.clone()))
        });
    }
}

fn airy(step: LinearRefStepStrat, r_end: f64) -> impl FnMut(Bencher, usize) {
    move |bencher, channels| {
        let (w, id) = (CoupledLennardJones::new(channels), Matrix::identity(channels, channels));

        bench_propagation(bencher, r_end, || {
            AiryLogDerivative::new(&w, step.clone(), boundary(id.clone()))
        });
    }
}

/// [`LennardJones`] in every channel, less the thresholds, with a coupling `~r^-6`. Half of the
/// channels are closed at long range.
struct CoupledLennardJones {
    potential: LennardJones,
    thresholds: Vec<f64>,
    coupling: Matrix,
}

impl CoupledLennardJones {
    fn new(channels: usize) -> Self {
        Self {
            potential: LennardJones::new(),
            // evenly spread over twice the energy
            thresholds: (0..channels).map(|i| 40. * (i as f64 + 0.5) / channels as f64).collect(),
            coupling: Matrix::from_fn(channels, channels, |i, j| {
                if i == j { 0. } else { 200. / (1. + i.abs_diff(j) as f64) }
            }),
        }
    }
}

impl WMatrix<f64> for CoupledLennardJones {
    fn size(&self) -> usize {
        self.thresholds.len()
    }

    fn value_inplace(&self, r: f64, value: &mut Matrix) {
        let (w, r_6) = (self.potential.w(r), r.powi(-6));

        for (j, threshold) in self.thresholds.iter().enumerate() {
            for (value, coupling) in value.col_mut(j).iter_mut().zip(self.coupling.col(j).iter()) {
                *value = coupling * r_6;
            }
            value[(j, j)] = w - threshold;
        }
    }
}
