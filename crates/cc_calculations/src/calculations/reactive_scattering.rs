// Based on "Cold Collision Dynamics of NH Radicals" Janssen

use anyhow::{
    Result,
    ensure,
};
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
use hilbert_space::faer::diag::Diag;
use hilbert_space::faer::linalg::matmul::matmul;
use hilbert_space::faer::linalg::solvers::DenseSolveCore;
use hilbert_space::faer::{
    Accum,
    Mat,
    Par,
    Side,
    c64,
};
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::entrance::Entrance;
use crate::calculations::scattering::{
    ScatteringData,
    TwoSegmentPropagator,
    ensure_open_entrance,
    ensure_unmixed_entrance,
};
use crate::{
    ModifierRecipe,
    ModifierRegistry,
    SingleCalc,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ReactiveScatteringCalcInput {
    /// The channel in which the particles collide.
    pub entrance: Entrance,
    /// The collision energy above the threshold of the entrance channel.
    pub energy: Scalar<Energy>,

    /// The distance of the absorbing boundary condition; no outward flux in open channels is
    /// present at this position.
    pub r_min: Scalar<Length>,
    /// The distance where the solution is matched to that of free particles, where the potential is
    /// negligible.
    pub r_max: Scalar<Length>,

    /// Whether to save also the S matrix between the channels open at `r_min`, `s_00_matrix`, from
    /// which the results for a partial absorption can be obtained.
    #[serde(default)]
    pub short_range_reflection: bool,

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
            ModifierRecipe::set_calc(|c: &mut ReactiveScatteringCalcInput, s: &usize| c.entrance = (*s).into()),
        )
}

#[derive(Default)]
pub struct ReactiveScatteringCalc;

impl<I> SingleCalc<I> for ReactiveScatteringCalc {
    type Input = ReactiveScatteringCalcInput;
    type Data = ScatteringData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ReactiveScatteringCalcInput,
    ) -> impl IntoIterator<Item = Result<ScatteringData>> {
        [reactive_scattering(system, input)]
    }
}

/// Returns the S matrix of a collision with the absorbing boundary at `r_min`.
fn reactive_scattering<I>(system: &mut System<I>, input: &ReactiveScatteringCalcInput) -> Result<ScatteringData> {
    let converter = atomic_units::units_converter();
    let energy = converter.scalar_value(&input.energy);
    let w_matrix = crate::collision_w_matrix(system, energy, &input.entrance)?;
    ensure_open_entrance(w_matrix.asymptote())?;
    let states = system.asymptotic_states();
    ensure_unmixed_entrance(w_matrix.asymptote(), &states)?;

    let r_min = converter.scalar_value(&input.r_min);
    let r_max = converter.scalar_value(&input.r_max);
    ensure!(
        r_min < r_max,
        "expected r_min < r_max, got {:?} and {:?}",
        input.r_min,
        input.r_max
    );

    let size = w_matrix.size();
    let boundary_out = Boundary {
        r_start: r_min,
        direction: Direction::Outwards,
        value: w_matrix.id().to_owned(),
        derivative: Matrix::zeros(size, size),
    };
    let boundary_in = Boundary {
        r_start: r_max,
        direction: Direction::Inwards,
        value: w_matrix.id().to_owned(),
        derivative: Matrix::zeros(size, size),
    };

    let (f_0, f_n) = regular_solutions(&input.propagator, boundary_out, r_max, &w_matrix);
    let f_0 = Mat::from_fn(f_0.nrows(), f_0.ncols(), |i, j| c64::from(f_0[(i, j)]));
    let f_n = Mat::from_fn(f_n.nrows(), f_n.ncols(), |i, j| c64::from(f_n[(i, j)]));

    let (g_n, g_0) = regular_solutions(&input.propagator, boundary_in, r_min, &w_matrix);
    let g_0 = Mat::from_fn(g_0.nrows(), g_0.ncols(), |i, j| c64::from(g_0[(i, j)]));
    let g_n = Mat::from_fn(g_n.nrows(), g_n.ncols(), |i, j| c64::from(g_n[(i, j)]));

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
            // exp(-i k (r - r_min)) / sqrt(k): with the phase 0 at r_min its conjugate is the wave
            // from short range, for which the S matrix on all open channels is symmetric
            outflux_0[i] = c64::from(1. / momentum.sqrt());
            outflux_deriv_0[i] = -c64::i() * momentum.sqrt();
        } else {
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

    let denominator_inv = denominator.partial_piv_lu().inverse();
    let s_n_matrix = -&denominator_inv * numerator;

    let s_0_matrix = -&g_o_terms * &f_0 * (&influx_deriv_n + &outflux_deriv_n * &s_n_matrix);

    let open_0: Vec<usize> = (0..size).filter(|&i| is_open_channel_0[i]).collect();
    let open_n = channels.open();
    let short_range = Mat::from_fn(open_0.len(), open_n.len(), |i, j| s_0_matrix[(open_0[i], open_n[j])]);

    let mut s_matrix = SMatrix::new(
        channels.open_block(s_n_matrix.as_ref()),
        channels.open_channels(),
        channels.open_entrance(),
    )
    .with_short_range(short_range);

    if input.short_range_reflection {
        // the waves from short range; the columns of the channels closed at r_min have no meaning
        // and are not used
        let influx_0 = outflux_0.conjugate();
        let influx_deriv_0 = outflux_deriv_0.conjugate();

        // reflection for a vanishing derivative at r_max
        let reflection = &g_o_terms * (influx_0 - &g_0 * influx_deriv_0);
        let s_n0_matrix = -denominator_inv * &g_n * (influx_deriv_0 + &outflux_deriv_0 * &reflection);
        let s_00_matrix = reflection - g_o_terms * &f_0 * &outflux_deriv_n * s_n0_matrix;

        let short_range = |i, j| s_00_matrix[(open_0[i], open_0[j])];
        s_matrix = s_matrix.with_short_range_reflection(Mat::from_fn(open_0.len(), open_0.len(), short_range));
    }

    Ok(ScatteringData {
        states: Some(states),
        ..ScatteringData::new(s_matrix, asymptote)
    })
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
    buffer: Matrix,
}

impl RegularSolutionInit {
    pub fn new(size: usize) -> Self {
        Self {
            f_start: Matrix::identity(size, size),
            buffer: Matrix::zeros(size, size),
        }
    }
}

impl ConnectionWatcher<Matrix> for RegularSolutionInit {
    fn connection_at(&mut self, _r: f64, connection: &Matrix) {
        matmul(&mut self.buffer, Accum::Replace, &self.f_start, connection, 1.0, Par::Seq);
        std::mem::swap(&mut self.f_start, &mut self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan::asymptotic::AsymptoticChannels;
    use hilbert_space::faer::Scale;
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

    fn calculate(params: Params, entrance: usize) -> ScatteringData {
        let mut system = toy(params, Default::default()).system;

        single(ReactiveScatteringCalc.calculate(&mut system, &mut input(entrance))).unwrap()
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
        let w_matrix = crate::collision_w_matrix(&mut system, ENERGY, &0.into()).unwrap();
        let channels = AsymptoticChannels::new(w_matrix.asymptote()).open_channels();
        assert_eq!(channels.iter().map(|x| x.l).collect::<Vec<_>>(), [0, 0, 0, 1]);

        let s_matrix = calculate(params(), 0).s_matrix;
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

            for i in 0..channels.len() {
                let element = s_matrix.s_matrix()[(i, j)];
                let expected = if i == j { expected } else { c64::from(0.0) };
                let error = (element - expected).norm();
                assert!(error < 1e-8, "({i}, {j}): {element} != {expected}");
            }
            assert_approx_eq!(s_matrix.reactive_probability(j), 1.0 - expected.norm_sqr(), 1e-8);
        }
    }

    /// `S` and `S_0` are the columns of a unitary matrix also with coupled channels.
    #[test]
    fn test_unitarity() {
        let s_matrix = calculate(Params::default(), 0).s_matrix;
        let (s, s_0) = (s_matrix.s_matrix(), s_matrix.short_range().unwrap());
        let n = s.nrows();
        assert!(s_0.nrows() > 1);
        assert!(s[(0, 1)].norm() > 1e-3, "channels not coupled");

        for j in 0..n {
            for k in 0..n {
                let product: c64 = (s.row_iter().chain(s_0.row_iter())).map(|row| row[j].conj() * row[k]).sum();
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!((product - expected).norm() < 1e-9, "({j}, {k}): {product}");
                assert!((s[(j, k)] - s[(k, j)]).norm() < 1e-9, "S not symmetric at ({j}, {k})");
            }
        }
    }

    /// Returns the results with `s_00_matrix` for a potential of the given depth.
    fn with_reflection(depth: f64) -> SMatrix {
        let params = Params {
            depth,
            ..Default::default()
        };
        let mut system = toy(params, Default::default()).system;
        let mut input = ReactiveScatteringCalcInput {
            short_range_reflection: true,
            ..input(0)
        };

        single(ReactiveScatteringCalc.calculate(&mut system, &mut input))
            .unwrap()
            .s_matrix
    }

    /// The matrix of the blocks `S`, `S_0^T`, `S_0` and `S_00` is unitary and symmetric.
    #[test]
    fn test_short_range_reflection_unitarity() {
        assert!(calculate(Params::default(), 0).s_matrix.short_range_reflection().is_none());

        for depth in [-3.0, 0.5] {
            let s_matrix = with_reflection(depth);
            let s = s_matrix.s_matrix();
            let s_0 = s_matrix.short_range().unwrap();
            let s_00 = s_matrix.short_range_reflection().unwrap();

            let n = s.nrows();
            let size = n + s_0.nrows();
            let full = Mat::from_fn(size, size, |i, j| match (i < n, j < n) {
                (true, true) => s[(i, j)],
                (true, false) => s_0[(j - n, i)],
                (false, true) => s_0[(i - n, j)],
                (false, false) => s_00[(i - n, j - n)],
            });
            let unitarity = (full.adjoint() * &full - Mat::<c64>::identity(size, size)).norm_max();
            let asymmetry = (&full - full.transpose()).norm_max();
            assert!(unitarity < 1e-10, "depth = {depth}: {unitarity:e}");
            assert!(asymmetry < 1e-10, "depth = {depth}: {asymmetry:e}");
        }
    }

    /// The total reflection `ρ = exp(iδ)` at `r_min` gives the wave `cos(k (r - r_min) + δ / 2)`
    /// there, so the S matrix is also that of the solution propagated from its real log-derivative
    /// `-k tan(δ / 2)`, and `κ` in the closed channels.
    #[test]
    fn test_total_reflection() {
        for (depth, closed) in [(-3.0, false), (0.5, true)] {
            let params = Params {
                depth,
                ..Default::default()
            };
            let mut system = toy(params, Default::default()).system;
            let w_matrix = crate::collision_w_matrix(&mut system, ENERGY, &0.into()).unwrap();
            let size = w_matrix.size();
            let mut values = Matrix::zeros(size, size);
            w_matrix.value_inplace(R_MIN, &mut values);
            let levels = values.self_adjoint_eigen(Side::Lower).unwrap();

            let absorbed = with_reflection(depth);
            let s_0 = absorbed.short_range().unwrap();
            let s_00 = absorbed.short_range_reflection().unwrap();
            assert_eq!(s_0.nrows() < size, closed, "depth = {depth}");

            for delta in [-2.0_f64, 0.0, 1.0] {
                let mut log_deriv = Diag::zeros(size);
                for (i, &w) in levels.S().column_vector().iter().enumerate() {
                    log_deriv[i] = if w > 0.0 {
                        -w.sqrt() * (delta / 2.0).tan()
                    } else {
                        (-w).sqrt()
                    };
                }
                let boundary = Boundary {
                    r_start: R_MIN,
                    direction: Direction::Outwards,
                    value: Matrix::identity(size, size),
                    derivative: levels.U() * log_deriv * levels.U().transpose(),
                };
                let input = input(0);
                let sol = input.propagator.propagate_to(&input.r_max, boundary, &w_matrix);
                let expected = SMatrix::from_log_deriv(&sol, &w_matrix);

                let rho = Scale(c64::from_polar(1.0, delta));
                let inverse = (Mat::<c64>::identity(s_00.nrows(), s_00.nrows()) - s_00 * rho)
                    .partial_piv_lu()
                    .inverse();
                let s = absorbed.s_matrix() + s_0.transpose() * rho * inverse * s_0;

                let error = (s - expected.s_matrix()).norm_max();
                assert!(error < 1e-10, "depth = {depth}, delta = {delta}: {error:e}");
            }
        }
    }

    #[test]
    fn test_named_entrance() {
        let params = Params {
            named: true,
            ..Default::default()
        };
        let mut system = toy(params, Default::default()).system;
        let mut calculate = |entrance| {
            let mut input = ReactiveScatteringCalcInput { entrance, ..input(0) };
            single(ReactiveScatteringCalc.calculate(&mut system, &mut input))
        };

        let name = serde_json::from_value(json!({ "type": "labels", "l": 0, "k": 0.5, "s": 0 })).unwrap();
        let (named, indexed) = (calculate(name).unwrap(), calculate(1.into()).unwrap());
        assert_eq!(named.s_matrix.channels()[named.s_matrix.entrance_number()].index, 1);
        assert_eq!(named.s_matrix.s_matrix(), indexed.s_matrix.s_matrix());
        assert_eq!(named.names().unwrap().exchange_factor(1), 1);

        assert!(calculate(6.into()).is_err());
    }

    #[test]
    fn test_r_min_above_r_max() {
        let mut system = toy(Params::default(), Default::default()).system;
        let mut input = ReactiveScatteringCalcInput {
            r_min: input(0).r_max,
            ..input(0)
        };

        let error = single(ReactiveScatteringCalc.calculate(&mut system, &mut input)).unwrap_err();
        assert!(error.to_string().contains("expected r_min < r_max"), "{error}");
    }

    /// Channels of equal energies cannot be the entrance if they are named by their energies, but
    /// can without names.
    #[test]
    fn test_mixed_entrance() {
        let result = |named, mixing| {
            let params = Params {
                named,
                by_energy: true,
                mixing,
                ..Default::default()
            };
            let mut system = toy(params, Default::default()).system;

            single(ReactiveScatteringCalc.calculate(&mut system, &mut input(1)))
        };

        assert_eq!(
            result(true, 0.0).unwrap_err().to_string(),
            "the entrance channel is an arbitrary mixture of the channels (l = 0, k = -1/2, s = 0), \
             (l = 0, k = 1/2, s = 0), (l = 0, k = 3/2, s = 0): they have equal energies and the problem names the \
             channels only by energies"
        );
        assert!(result(true, 0.25).is_ok());
        assert!(result(false, 0.0).is_ok());
    }
}
