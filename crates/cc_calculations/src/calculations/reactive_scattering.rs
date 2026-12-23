// Based on "Cold Collision Dynamics of NH Radicals" Janssen

use std::f64::consts::PI;

use cc_system::System;
use coupled_chan::asymptotic::{
    AsymptoticChannels,
    FreeSolutions,
};
use coupled_chan::cc_propagator::{
    Boundary,
    ConnectionWatcher,
    Direction,
};
use coupled_chan::multi_channel::{
    LogDerivMethod,
    Matrix,
    WMatrix,
};
use coupled_chan::s_matrix::SMatrix;
use hilbert_space::faer::complex::Complex64;
use hilbert_space::faer::diag::Diag;
use hilbert_space::faer::linalg::solvers::DenseSolveCore;
use hilbert_space::faer::{
    Mat,
    Side,
    c64,
};
use serde::{
    Deserialize,
    Serialize,
};
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::scattering::TwoSegmentPropagator;
use crate::calculations::{
    self,
};
use crate::{
    ModifierRecipe,
    ModifierRegistry,
    ScatteringCalc,
    SingleCalc,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ReactiveScatteringCalcInput {
    pub entrance: usize,
    pub energy: Scalar<Energy>,

    pub r_min: Scalar<Length>,
    pub r_max: Scalar<Length>,

    #[serde(flatten)]
    pub propagator: TwoSegmentPropagator,
}

pub fn reactive_scattering_mods<I: 'static>() -> ModifierRegistry<I, ReactiveScatteringCalcInput> {
    ModifierRegistry::new()
        .with(
            "energy",
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, e: &Scalar<Energy>| c.energy = e.clone()),
        )
        .with(
            "r_min",
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, r: &Scalar<Length>| c.r_min = r.clone()),
        )
        .with(
            "r_max",
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, r: &Scalar<Length>| c.r_max = r.clone()),
        )
        .with(
            "step_scaling",
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, s: &f64| c.propagator.scale_step(*s)),
        )
        .with(
            "entrance",
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, s: &usize| c.entrance = *s),
        )
}

pub struct ReactiveScatteringCalc(ScatteringCalc);

impl ReactiveScatteringCalc {
    pub fn new() -> Self {
        Self(ScatteringCalc)
    }
}

impl<I> SingleCalc<I> for ReactiveScatteringCalc {
    type Input = ReactiveScatteringCalcInput;
    type Data = ReactiveSMatrixData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ReactiveScatteringCalcInput,
    ) -> impl IntoIterator<Item = anyhow::Result<ReactiveSMatrixData>> {
        let converter = atomic_units::units_converter();
        let energy = converter.scalar_value(&input.energy);
        let w_matrix = crate::collision_w_matrix(system, energy, input.entrance);

        let r_min = converter.scalar_value(&input.r_min);
        let r_max = converter.scalar_value(&input.r_max);

        let boundary_out = Boundary {
            r_start: r_min,
            direction: Direction::Outwards,
            value: w_matrix.id().to_owned(),
            derivative: 0. * w_matrix.id(),
        };
        let boundary_in = Boundary {
            r_start: r_max,
            direction: Direction::Inwards,
            value: w_matrix.id().to_owned(),
            derivative: 0. * w_matrix.id(),
        };

        let (f_0, f_n) = regular_solutions(&input.propagator, boundary_out, r_max, &w_matrix);
        let f_0 = Mat::from_fn(f_0.nrows(), f_0.ncols(), |i, j| c64::from(f_0[(i, j)]));
        let f_n = Mat::from_fn(f_n.nrows(), f_n.ncols(), |i, j| c64::from(f_n[(i, j)]));

        let (g_n, g_0) = regular_solutions(&input.propagator, boundary_in, r_min, &w_matrix);
        let g_0 = Mat::from_fn(g_0.nrows(), g_0.ncols(), |i, j| c64::from(g_0[(i, j)]));
        let g_n = Mat::from_fn(g_n.nrows(), g_n.ncols(), |i, j| c64::from(g_n[(i, j)]));

        let size = w_matrix.size();
        let asymptote = &w_matrix.asymptote();
        let channels = AsymptoticChannels::new(asymptote);

        let transf: Mat<c64> = if let Some(transformation) = asymptote.transformation() {
            Mat::from_fn(transformation.nrows(), transformation.ncols(), |i, j| {
                c64::from(transformation[(i, j)])
            })
        } else {
            Mat::identity(size, size)
        };

        let mut outflux_n = Diag::zeros(size);
        let mut outflux_deriv_n = Diag::zeros(size);
        let mut influx_n = Diag::zeros(size);
        let mut influx_deriv_n = Diag::zeros(size);

        for (i, channel) in channels.iter().enumerate() {
            let FreeSolutions {
                regular: [j, j_deriv],
                irregular: [n, n_deriv],
            } = channel.free_with_derivative(r_max);

            if channel.is_open {
                influx_n[i] = c64::new(j, n);
                influx_deriv_n[i] = c64::new(j_deriv, n_deriv);

                outflux_n[i] = c64::new(j, -n);
                outflux_deriv_n[i] = c64::new(j_deriv, -n_deriv);
            } else {
                influx_n[i] = c64::from(j);
                influx_deriv_n[i] = c64::from(j_deriv);

                outflux_n[i] = c64::from(n);
                outflux_deriv_n[i] = c64::from(n_deriv);
            }
        }

        let influx_n = &transf * influx_n;
        let influx_deriv_n = &transf * influx_deriv_n;
        let outflux_n = &transf * outflux_n;
        let outflux_deriv_n = &transf * outflux_deriv_n;

        let mut values = Matrix::zeros(size, size);
        w_matrix.value_inplace(r_min, &mut values);

        let levels = values.self_adjoint_eigen(Side::Lower).unwrap();

        let is_open_channel_0 = levels.S().column_vector().iter().map(|&val| val > 0.).collect::<Vec<bool>>();
        let momenta_0: Vec<f64> = levels.S().column_vector().iter().map(|&val| val.abs().sqrt()).collect();

        let mut outflux_0 = Diag::zeros(size);
        let mut outflux_deriv_0 = Diag::zeros(size);
        let transf_0 = levels.U();
        let transf_0 = Mat::from_fn(size, size, |i, j| c64::from(transf_0[(i, j)]));

        for i in 0..size {
            let momentum = momenta_0[i];
            if is_open_channel_0[i] {
                outflux_0[i] = c64::from_polar(1. / momentum.sqrt(), -momentum * r_min);
                outflux_deriv_0[i] = -c64::i() * c64::from_polar(momentum.sqrt(), -momentum * r_min);
            } else {
                // outflux_0[i] = c64::from(momentum * r_min);
                // outflux_deriv_0[i] = c64::from(momentum * r_min) * momentum;

                outflux_0[i] = c64::from(1.);
                outflux_deriv_0[i] = c64::from(momentum);
            }
        }

        let outflux_0 = &transf_0 * outflux_0;
        let outflux_deriv_0 = &transf_0 * outflux_deriv_0;

        let g_o_terms = (&g_0 * &outflux_deriv_0 - &outflux_0).partial_piv_lu().inverse();
        let g_o_g_o_terms = &g_n * &outflux_deriv_0 * &g_o_terms * &f_0;

        let denominator = (&f_n * &outflux_deriv_n - &outflux_n) - &g_o_g_o_terms * &outflux_deriv_n;
        let numerator = (&f_n * &influx_deriv_n - &influx_n) - &g_o_g_o_terms * &influx_deriv_n;

        let s_n_matrix = -denominator.partial_piv_lu().inverse() * numerator;

        let s_0_matrix = -g_o_terms * &f_0 * (&influx_deriv_n + &outflux_deriv_n * &s_n_matrix);

        let open_0: Vec<usize> = (0..size).filter(|&i| is_open_channel_0[i]).collect();
        let open_n = channels.open();
        let short_range = Mat::from_fn(open_0.len(), open_n.len(), |i, j| s_0_matrix[(open_0[i], open_n[j])]);

        let s_matrix = SMatrix::new(
            channels.open_block(s_n_matrix.as_ref()),
            channels.open_channels(),
            channels.open_entrance(),
        )
        .with_short_range(short_range);

        let s_matrix_data = ReactiveSMatrixData::new(&s_matrix);

        [Ok(s_matrix_data)]
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReactiveSMatrixData {
    pub s_matrix_vec: Vec<Vec<Complex64>>,
    /// `S_0,ij` from the open channel `j` to the channel `i` open at `r_min`, see
    /// [`SMatrix::short_range`]. Empty if no channel is open there.
    pub reactive_s_matrix_vec: Vec<Vec<Complex64>>,
    pub reactive_s_matrix_norm_sqr: Vec<f64>,
    pub momenta: Vec<f64>,
    pub entrance_nr: usize,

    pub cross_sects_to: Vec<f64>,
    /// `π/k² Σ_i |S_ij|²` of the entrance channel `j` over the channels `i` of other states.
    pub inelastic_cross_sect: f64,
    pub reactive_cross_sect: f64,
    pub s_length: Complex64,
}

impl ReactiveSMatrixData {
    /// Creates the data of `s_matrix`; the cross sections are those of its entrance channel only.
    pub fn new(s_matrix: &SMatrix) -> Self {
        let entrance = s_matrix.entrance_number();
        let probabilities = s_matrix.probabilities_from(entrance);
        let unit_cross_sect = PI / s_matrix.entrance_momentum().powi(2);

        Self {
            s_matrix_vec: calculations::mat_as_nested_vec(s_matrix.s_matrix()),
            reactive_s_matrix_vec: s_matrix.short_range().map_or(vec![], calculations::mat_as_nested_vec),
            reactive_s_matrix_norm_sqr: (0..s_matrix.channels().len())
                .map(|j| s_matrix.reactive_probability(j))
                .collect(),
            momenta: s_matrix.momenta(),
            entrance_nr: entrance,
            cross_sects_to: s_matrix.cross_sects_entrance(),
            inelastic_cross_sect: unit_cross_sect * probabilities.inelastic,
            reactive_cross_sect: unit_cross_sect * probabilities.reactive,
            s_length: s_matrix.scattering_length(),
        }
    }
}

fn regular_solutions(
    propagator: &TwoSegmentPropagator,
    boundary: Boundary<Matrix>,
    r_end: f64,
    w_matrix: &impl WMatrix<f64>,
) -> (Matrix, Matrix) {
    let mut regular_solution = RegularSolutionInit::new(w_matrix.size());
    let converter = atomic_units::units_converter();

    let sol = match (&propagator.segment_change, &propagator.long_range_propagator) {
        (Some(r_change), Some(lr_propagator)) => {
            let r_change = converter.scalar_value(r_change);
            if (boundary.r_start >= r_change && matches!(boundary.direction, Direction::Outwards))
                || (r_end >= r_change && matches!(boundary.direction, Direction::Inwards))
            {
                let mut propagator = lr_propagator.propagator(boundary, w_matrix);
                propagator.insert_watcher(&mut regular_solution);

                propagator.propagate_to(r_end).to_owned()
            } else if (boundary.r_start <= r_change && matches!(boundary.direction, Direction::Inwards))
                || (r_end <= r_change && matches!(boundary.direction, Direction::Outwards))
            {
                let mut propagator = propagator.propagator.propagator(boundary, w_matrix);
                propagator.insert_watcher(&mut regular_solution);

                propagator.propagate_to(r_end).to_owned()
            } else if matches!(boundary.direction, Direction::Inwards) {
                let mut lr_propagator = lr_propagator.propagator(boundary, w_matrix);
                lr_propagator.insert_watcher(&mut regular_solution);
                let solution = lr_propagator.propagate_to(r_change).to_owned();
                let nodes = lr_propagator.nodes();
                drop(lr_propagator);

                let mut propagator = propagator.propagator.transfer_propagator(solution, nodes, w_matrix);
                propagator.insert_watcher(&mut regular_solution);
                propagator.propagate_to(r_end).to_owned()
            } else {
                let mut propagator = propagator.propagator.propagator(boundary, w_matrix);
                propagator.insert_watcher(&mut regular_solution);

                let solution = propagator.propagate_to(r_change).to_owned();
                let nodes = propagator.nodes();
                drop(propagator);

                let mut lr_propagator = lr_propagator.transfer_propagator(solution, nodes, w_matrix);
                lr_propagator.insert_watcher(&mut regular_solution);

                lr_propagator.propagate_to(r_end).to_owned()
            }
        }
        _ => {
            let mut propagator = propagator.propagator.propagator(boundary, w_matrix);
            propagator.insert_watcher(&mut regular_solution);

            propagator.propagate_to(r_end).to_owned()
        }
    };

    let f_end = sol.sol.0.partial_piv_lu().inverse();

    (regular_solution.f_start * &f_end, f_end)
}

/// solution f for which f'(r_start) = 0, f'(r_end) = 1
pub struct RegularSolutionInit {
    pub f_start: Matrix,
}

impl RegularSolutionInit {
    pub fn new(size: usize) -> Self {
        Self {
            f_start: Matrix::identity(size, size),
        }
    }
}

impl ConnectionWatcher<Matrix> for RegularSolutionInit {
    fn connection_at(&mut self, _r: f64, connection: &Matrix) {
        self.f_start = &self.f_start * connection
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan::asymptotic::AsymptoticChannels;
    use serde_json::json;

    use super::*;
    use crate::toy::{
        Params,
        single,
        toy,
    };

    const ENERGY: f64 = 2.2;
    const R_MIN: f64 = 3.0;

    fn input(entrance: usize) -> ReactiveScatteringCalcInput {
        serde_json::from_value(json!({
            "entrance": entrance,
            "energy": [ENERGY, "au"],
            "r_min": [R_MIN, "bohr"],
            "r_max": [8.0, "bohr"],
            "propagator": { "type": "johnson_log_deriv", "step": { "type": "fixed", "dr": [2e-3, "bohr"] } }
        }))
        .unwrap()
    }

    fn calculate(params: Params, entrance: usize) -> ReactiveSMatrixData {
        let mut system = toy(params, Default::default()).system;

        single(ReactiveScatteringCalc::new().calculate(&mut system, &mut input(entrance))).unwrap()
    }

    /// Free waves absorbed at `r_min`, where the wave of a channel with `W(r_min) = k_0²` goes over
    /// to `exp(-i k_0 r)`: the S matrix is diagonal and known in closed form.
    #[test]
    fn test_free_absorption() {
        let params = || Params {
            depth: 0.0,
            ..Default::default()
        };
        let mut system = toy(params(), Default::default()).system;
        let w_matrix = crate::collision_w_matrix(&mut system, ENERGY, 0);
        let channels = AsymptoticChannels::new(w_matrix.asymptote()).open_channels();
        assert_eq!(channels.iter().map(|x| x.l).collect::<Vec<_>>(), [0, 0, 0, 1]);

        let data = calculate(params(), 0);
        for (j, channel) in channels.iter().enumerate() {
            let k = channel.momentum;
            // ĵ_l + i n̂_l = i^(l+1) e^{-ix} (1 - i l / x) for l = 0, 1
            let l = channel.l as f64;
            let x = k * R_MIN;
            let phase = c64::i().powu(channel.l + 1) * c64::from_polar(1.0, -x);
            let influx = phase * c64::new(1.0, -l / x);
            let influx_deriv = k * phase * (c64::new(0.0, l / (x * x)) - c64::i() * c64::new(1.0, -l / x));
            let y = c64::new(0.0, -(k * k - l * (l + 1.0) / (R_MIN * R_MIN)).sqrt());
            let expected = -(y * influx - influx_deriv) / (y * influx.conj() - influx_deriv.conj());

            for (i, row) in data.s_matrix_vec.iter().enumerate() {
                let expected = if i == j { expected } else { c64::from(0.0) };
                let error = (row[j] - expected).norm();
                assert!(error < 1e-8, "({i}, {j}): {} != {expected}", row[j]);
            }
            assert_approx_eq!(data.reactive_s_matrix_norm_sqr[j], 1.0 - expected.norm_sqr(), 1e-8);
        }
    }

    /// `S` and `S_0` are the columns of a unitary matrix also with coupled channels.
    #[test]
    fn test_unitarity() {
        let data = calculate(Params::default(), 0);
        let (s, s_0) = (&data.s_matrix_vec, &data.reactive_s_matrix_vec);
        let n = s.len();
        assert!(s_0.len() > 1);
        assert!(s[0][1].norm() > 1e-3, "channels not coupled");

        for j in 0..n {
            for k in 0..n {
                let product: c64 = s.iter().chain(s_0).map(|row| row[j].conj() * row[k]).sum();
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!((product - expected).norm() < 1e-9, "({j}, {k}): {product}");
                assert!((s[j][k] - s[k][j]).norm() < 1e-9, "S not symmetric at ({j}, {k})");
            }
        }
    }
}
