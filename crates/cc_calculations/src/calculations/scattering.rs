use std::sync::Arc;

use anyhow::{
    Result,
    bail,
    ensure,
};
use cc_dataset::arrow_array::ArrayRef;
use cc_dataset::arrow_schema::Field;
use cc_system::{
    AsymptoticStates,
    ChannelNames,
    System,
};
use coupled_chan::cc_propagator::step_strategy::{
    ConstRefStepStrat,
    LinearRefStepStrat,
};
use coupled_chan::cc_propagator::{
    self,
    BoundaryCondition,
    Direction,
    LogDeriv,
    Nodes,
    Solution,
};
use coupled_chan::coupling::{
    Asymptote,
    CollisionWMatrix,
    RCoupling,
};
use coupled_chan::multi_channel::airy::{
    AiryLogDerivative,
    AiryMethod,
};
use coupled_chan::multi_channel::diabatic_log_derivative::{
    JohnsonLogDerivative,
    JohnsonMethod,
    ManolopoulosLogDerivative,
    ManolopoulosMethod,
};
use coupled_chan::multi_channel::quasiadiabatic_log_derivative::{
    QuasiAdiabaticLogDerivative,
    QuasiAdiabaticMethod,
};
use coupled_chan::multi_channel::{
    LogDerivMethod,
    LogDerivativePropagator,
    Matrix,
    WMatrix,
};
use coupled_chan::s_matrix::SMatrix;
use hilbert_space::faer::c64;
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
    Mass,
};
use unit_systems::quantities::{
    Power,
    Scalar,
};

use crate::calculations::channel_record::{
    ChannelRow,
    channels_row,
    channels_type,
    label_fields,
};
use crate::calculations::collision_w_matrix;
use crate::calculations::entrance::Entrance;
use crate::dependence::SingleCalc;
use crate::modifier::{
    ModifierRecipe,
    ModifierRegistry,
};
use crate::record::{
    ColumnValue,
    Record,
    Tensor,
    with_quantity,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ScatteringCalcInput {
    /// The channel in which the particles collide.
    pub entrance: Entrance,
    /// The collision energy above the threshold of the entrance channel.
    pub energy: Scalar<Energy>,

    /// The boundary condition at `r_min`.
    #[serde(default)]
    pub boundary: Boundary,
    /// The distance where the propagation starts; all channels have to be classically forbidden
    /// there.
    pub r_min: Scalar<Length>,
    /// The distance where the solution is matched to that of free particles, where the potential is
    /// negligible.
    pub r_max: Scalar<Length>,

    #[serde(flatten)]
    pub propagator: TwoSegmentPropagator,
}

impl ScatteringCalcInput {
    /// Returns the S matrix of the solution propagated outwards from `r_min`.
    ///
    /// # Errors
    ///
    /// Returns an error if `r_min >= r_max`, a channel is locally open at `r_min`, or the entrance
    /// channel is closed.
    pub fn scattering(&self, w_matrix: &CollisionWMatrix<impl RCoupling>) -> Result<ScatteringData> {
        ensure_open_entrance(w_matrix.asymptote())?;
        let converter = atomic_units::units_converter();
        let r_min = converter.scalar_value(&self.r_min);
        let r_max = converter.scalar_value(&self.r_max);

        ensure!(
            r_min < r_max,
            "expected r_min < r_max, got {:?} and {:?}",
            self.r_min,
            self.r_max
        );

        let mut mat = Matrix::zeros(w_matrix.size(), w_matrix.size());
        w_matrix.value_inplace(r_min, &mut mat);
        let values = mat
            .self_adjoint_eigenvalues(hilbert_space::faer::Side::Lower)
            .expect("Could not diagonalize w_matrix at r_min");

        for v in values {
            ensure!(
                v < 0.0,
                "locally open channels at r_min = {:?} of the scattering calculation",
                self.r_min
            );
        }

        let boundary = self
            .boundary
            .condition()
            .multi_channel_boundary(r_min, Direction::Outwards, w_matrix);
        let sol = self.propagator.propagate_to(&self.r_max, boundary, w_matrix);

        Ok(ScatteringData::new(
            SMatrix::from_log_deriv(&sol, w_matrix),
            w_matrix.asymptote(),
        ))
    }
}

/// Returns an error if the entrance channel of `asymptote` is closed.
pub(crate) fn ensure_open_entrance(asymptote: &Asymptote) -> Result<()> {
    ensure!(
        asymptote.entrance_energy() < asymptote.energy,
        "closed entrance channel at the collision energy {:e} hartree",
        asymptote.system_params().energy
    );

    Ok(())
}

/// Returns an error if the entrance channel of `asymptote` has a name, but is an arbitrary mixture
/// of the `states` of several names ([`AsymptoticStates::mixed`]).
pub(crate) fn ensure_unmixed_entrance(asymptote: &Asymptote, states: &AsymptoticStates) -> Result<()> {
    let entrance = asymptote.system_params().entrance;
    let Some(names) = states.names.as_ref().filter(|_| states.mixed[entrance]) else {
        return Ok(());
    };

    let eigenstates = &states.eigenstates;
    let level = |i: usize| (eigenstates.levels.l[i], eigenstates.states[i]);
    let mixture: Vec<_> = (0..states.mixed.len())
        .filter(|&i| level(i) == level(entrance))
        .map(|i| names.text(i))
        .collect();

    bail!(
        "the entrance channel is an arbitrary mixture of the channels {}: they have equal energies and the problem \
         names the channels only by energies",
        mixture.join(", ")
    )
}

/// The S matrix of a collision, propagated outwards from `r_min`, where all channels must be
/// locally closed.
#[derive(Default)]
pub struct ScatteringCalc;

impl<I> SingleCalc<I> for ScatteringCalc {
    type Input = ScatteringCalcInput;
    type Data = ScatteringData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ScatteringCalcInput,
    ) -> impl IntoIterator<Item = Result<ScatteringData>> {
        let energy = atomic_units::units_converter().scalar_value(&input.energy);

        [collision_w_matrix(system, energy, &input.entrance).and_then(|w_matrix| {
            let states = system.asymptotic_states();
            ensure_unmixed_entrance(w_matrix.asymptote(), &states)?;

            Ok(ScatteringData {
                states: Some(states),
                ..input.scattering(&w_matrix)?
            })
        })]
    }
}

/// Modifiers of the scattering input: `energy`, `r_min`, `r_max` and `step_scaling` (scales the
/// propagation steps).
pub fn scattering_mods<I: 'static>() -> ModifierRegistry<I, ScatteringCalcInput> {
    ModifierRegistry::new()
        .with(
            "energy",
            ModifierRecipe::set_calc(|c: &mut ScatteringCalcInput, e: &Scalar<Energy>| c.energy = e.clone()),
        )
        .with(
            "r_min",
            ModifierRecipe::set_calc(|c: &mut ScatteringCalcInput, r: &Scalar<Length>| c.r_min = r.clone()),
        )
        .with(
            "r_max",
            ModifierRecipe::set_calc(|c: &mut ScatteringCalcInput, r: &Scalar<Length>| c.r_max = r.clone()),
        )
        .with(
            "step_scaling",
            ModifierRecipe::set_calc(|c: &mut ScatteringCalcInput, s: &f64| c.propagator.scale_step(*s)),
        )
}

/// The S matrix of a collision and the numbers needed to calculate cross sections and rates from
/// it, in atomic units.
///
/// As a [`Record`] it has the columns:
///
/// - `total_energy`, on the scale of the channel thresholds, and `reduced_mass`;
/// - `channels`: a list of the open channels with the `index`, `state`, `l`, `threshold` and
///   `momentum` of [`AsymptoticChannel`](coupled_chan::asymptotic::AsymptoticChannel), and the
///   `degeneracy`, `label` and `levels` from their [`ChannelName`](cc_system::ChannelName), null
///   without names; `mixed` is true for channels that are arbitrary mixtures with others of equal
///   threshold ([`AsymptoticStates::mixed`]), only sums over all of these are meaningful;
/// - `channel_fields`: what the numbers in `label` are, e.g. `l`, `m_l`, `f_a`, null without names;
/// - `signs_given`: whether the channels have consistent signs, as differential cross sections need
///   ([`AsymptoticStates::signs_given`]);
/// - `entrance_channel`: position of the entrance channel in `channels`;
/// - `exchange_factor`: [`AsymptoticStates::exchange_factor`] of the entrance channel, null if it
///   has no name and is not that of a prepared state;
/// - `s_matrix`: the matrix with the elements `S_ij` from channel `j` to `i`;
/// - `s_0_matrix`: the matrix [`SMatrix::short_range`], with one column per open channel, or null
///   for a calculation without absorption;
/// - `s_00_matrix`: the matrix [`SMatrix::short_range_reflection`], or null if it was not
///   calculated;
/// - `flux_defect`: [`SMatrix::flux_defect`].
#[derive(Debug, Clone)]
pub struct ScatteringData {
    pub s_matrix: SMatrix,
    pub total_energy: f64,
    pub red_mass: f64,
    /// The states of all channels, open and closed, with their names if the problem gives them.
    /// Without it, `mixed` and `signs_given` are null too.
    pub states: Option<Arc<AsymptoticStates>>,
}

impl ScatteringData {
    /// Creates the data of `s_matrix` calculated with the channels of `asymptote`, without their
    /// states.
    pub fn new(s_matrix: SMatrix, asymptote: &Asymptote) -> Self {
        Self {
            s_matrix,
            total_energy: asymptote.energy,
            red_mass: asymptote.system_params().mass,
            states: None,
        }
    }

    /// Returns the names of all channels, open and closed, if the problem gives them.
    pub fn names(&self) -> Option<&ChannelNames> {
        self.states.as_ref()?.names.as_ref()
    }
}

impl Record for ScatteringData {
    fn columns() -> Vec<Field> {
        vec![
            with_quantity(f64::field("total_energy"), Energy),
            with_quantity(f64::field("reduced_mass"), Mass),
            Field::new("channels", channels_type(true), true),
            Option::<Vec<Box<str>>>::field("channel_fields"),
            Option::<bool>::field("signs_given"),
            u32::field("entrance_channel"),
            Option::<u32>::field("exchange_factor"),
            Tensor::<c64, 2>::field("s_matrix"),
            Option::<Tensor<c64, 2>>::field("s_0_matrix"),
            Option::<Tensor<c64, 2>>::field("s_00_matrix"),
            f64::field("flux_defect"),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let s_matrix = &self.s_matrix;
        let channels: Vec<_> = s_matrix.channels().iter().map(ChannelRow::from).collect();
        let momenta = s_matrix.channels().iter().map(|x| x.momentum).collect();
        let states = self.states.as_deref();
        let entrance = s_matrix.channels()[s_matrix.entrance_number()].index;
        let exchange_factor = states.and_then(|states| states.exchange_factor(entrance));

        vec![
            self.total_energy.to_row(),
            self.red_mass.to_row(),
            channels_row(&channels, Some(momenta), states),
            label_fields(states).to_row(),
            states.map(|x| x.signs_given).to_row(),
            (s_matrix.entrance_number() as u32).to_row(),
            exchange_factor.to_row(),
            Tensor::from(s_matrix.s_matrix()).to_row(),
            s_matrix.short_range().map(Tensor::from).to_row(),
            s_matrix.short_range_reflection().map(Tensor::from).to_row(),
            s_matrix.flux_defect().to_row(),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
#[schemars(deny_unknown_fields)]
pub enum CoupledChanPropagator {
    /// The log-derivative method of Johnson.
    JohnsonLogDeriv {
        /// How the step length is chosen.
        step: ConstRefStep,
    },
    /// The log-derivative method of Manolopoulos with a diabatic reference potential.
    ManolopoulosLogDeriv {
        /// How the step length is chosen.
        step: ConstRefStep,
    },
    /// The log-derivative method with a quasi-adiabatic reference potential.
    QuasiAdiabaticLogDeriv {
        /// How the step length is chosen.
        step: ConstRefStep,
    },
    /// The log-derivative method with a linear reference potential, suited for long steps at long
    /// range.
    AiryLogDeriv {
        /// How the step length is chosen.
        step: LinearRefStep,
    },
}

impl LogDerivMethod for CoupledChanPropagator {
    fn propagator<'a, W: WMatrix<f64>>(
        &self,
        boundary: cc_propagator::Boundary<Matrix>,
        w: &'a W,
    ) -> Box<dyn LogDerivativePropagator<'a> + 'a> {
        match self {
            CoupledChanPropagator::JohnsonLogDeriv { step } => {
                JohnsonMethod { step: step.get_step() }.propagator(boundary, w)
            }
            CoupledChanPropagator::ManolopoulosLogDeriv { step } => {
                ManolopoulosMethod { step: step.get_step() }.propagator(boundary, w)
            }
            CoupledChanPropagator::AiryLogDeriv { step } => AiryMethod { step: step.get_step() }.propagator(boundary, w),
            CoupledChanPropagator::QuasiAdiabaticLogDeriv { step } => {
                QuasiAdiabaticMethod { step: step.get_step() }.propagator(boundary, w)
            }
        }
    }
}

impl CoupledChanPropagator {
    pub fn transfer_propagator<'a, W: WMatrix<f64>>(
        &self,
        solution: Solution<LogDeriv<Matrix>>,
        nodes: Nodes,
        w_matrix: &'a W,
    ) -> Box<dyn LogDerivativePropagator<'a> + 'a> {
        match self {
            CoupledChanPropagator::JohnsonLogDeriv { step } => Box::new(JohnsonLogDerivative::from_log_derivative(
                w_matrix,
                step.get_step(),
                solution,
                nodes,
            )),
            CoupledChanPropagator::ManolopoulosLogDeriv { step } => Box::new(
                ManolopoulosLogDerivative::from_log_derivative(w_matrix, step.get_step(), solution, nodes),
            ),
            CoupledChanPropagator::AiryLogDeriv { step } => Box::new(AiryLogDerivative::from_log_derivative(
                w_matrix,
                step.get_step(),
                solution,
                nodes,
            )),
            CoupledChanPropagator::QuasiAdiabaticLogDeriv { step } => Box::new(
                QuasiAdiabaticLogDerivative::from_log_derivative(w_matrix, step.get_step(), solution, nodes),
            ),
        }
    }

    pub fn scale_step(&mut self, scaling: f64) {
        match self {
            CoupledChanPropagator::JohnsonLogDeriv { step } => step.scale_step(scaling),
            CoupledChanPropagator::ManolopoulosLogDeriv { step } => step.scale_step(scaling),
            CoupledChanPropagator::AiryLogDeriv { step } => step.scale_step(scaling),
            CoupledChanPropagator::QuasiAdiabaticLogDeriv { step } => step.scale_step(scaling),
        }
    }
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
#[schemars(deny_unknown_fields)]
pub struct TwoSegmentPropagator {
    /// The propagator, below `segment_change` if there are two segments.
    pub propagator: CoupledChanPropagator,

    /// The distance above which `long_range_propagator` is used; has an effect only if both are
    /// given.
    #[serde(default)]
    pub segment_change: Option<Scalar<Length>>,
    /// The propagator above `segment_change`; has an effect only if both are given.
    #[serde(default)]
    pub long_range_propagator: Option<CoupledChanPropagator>,
}

impl TwoSegmentPropagator {
    pub fn propagate_to(
        &self,
        r: &Scalar<Length>,
        boundary: cc_propagator::Boundary<Matrix>,
        w_matrix: &impl WMatrix<f64>,
    ) -> Solution<LogDeriv<Matrix>> {
        let converter = atomic_units::units_converter();
        let r = converter.scalar_value(r);

        match (&self.segment_change, &self.long_range_propagator) {
            (Some(r_change), Some(lr_propagator)) => {
                let r_change = converter.scalar_value(r_change);
                if (boundary.r_start >= r_change && matches!(boundary.direction, Direction::Outwards))
                    || (r >= r_change && matches!(boundary.direction, Direction::Inwards))
                {
                    return lr_propagator.propagator(boundary, w_matrix).propagate_to(r).to_owned();
                } else if (boundary.r_start <= r_change && matches!(boundary.direction, Direction::Inwards))
                    || (r <= r_change && matches!(boundary.direction, Direction::Outwards))
                {
                    return self.propagator.propagator(boundary, w_matrix).propagate_to(r).to_owned();
                } else if matches!(boundary.direction, Direction::Inwards) {
                    let mut propagator = lr_propagator.propagator(boundary, w_matrix);
                    let solution = propagator.propagate_to(r_change).to_owned();
                    let nodes = propagator.nodes();

                    self.propagator
                        .transfer_propagator(solution.to_owned(), nodes, w_matrix)
                        .propagate_to(r)
                        .to_owned()
                } else {
                    let mut propagator = self.propagator.propagator(boundary, w_matrix);
                    let solution = propagator.propagate_to(r_change).to_owned();
                    let nodes = propagator.nodes();

                    lr_propagator
                        .transfer_propagator(solution.to_owned(), nodes, w_matrix)
                        .propagate_to(r)
                        .to_owned()
                }
            }
            _ => self.propagator.propagator(boundary, w_matrix).propagate_to(r).to_owned(),
        }
    }

    pub fn scale_step(&mut self, scaling: f64) {
        self.propagator.scale_step(scaling);
        if let Some(lr) = &mut self.long_range_propagator {
            lr.scale_step(scaling);
        }
    }
}

/// The choice of the step for methods with a constant reference potential.
#[derive(Clone, Debug, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum ConstRefStep {
    /// Steps of the same length.
    Fixed {
        /// The length of a step.
        dr: Scalar<Length>,
    },
    /// Steps that are a fraction of the local wavelength; a step is at most twice as long as the
    /// previous one.
    LocalWavelength {
        /// The shortest step, also the first one.
        dr_min: Scalar<Length>,
        /// The longest step.
        dr_max: Scalar<Length>,
        /// The number of steps per local wavelength.
        wave_ratio: f64,
    },
    /// Different steps below and above a distance.
    Transitioned {
        /// The distance where the choice of the step changes.
        transition_point: Scalar<Length>,
        /// The steps at distances below `transition_point`.
        before: Box<ConstRefStep>,
        /// The steps at distances from `transition_point` on.
        after: Box<ConstRefStep>,
    },
}

impl ConstRefStep {
    pub fn get_step(&self) -> ConstRefStepStrat {
        match self {
            ConstRefStep::Fixed { dr } => {
                let converter = atomic_units::units_converter();

                ConstRefStepStrat::Fixed {
                    dr: converter.scalar_value(dr),
                }
            }
            ConstRefStep::LocalWavelength {
                dr_min,
                dr_max,
                wave_ratio,
            } => {
                let converter = atomic_units::units_converter();
                let dr_min = converter.scalar_value(dr_min);
                let dr_max = converter.scalar_value(dr_max);

                ConstRefStepStrat::LocalWavelength {
                    dr_min,
                    dr_max,
                    wave_ratio: *wave_ratio,
                }
            }
            ConstRefStep::Transitioned {
                transition_point,
                before,
                after,
            } => {
                let converter = atomic_units::units_converter();
                let transition_point = converter.scalar_value(transition_point);

                ConstRefStepStrat::Transitioned {
                    transition_point,
                    before: Box::new(before.get_step()),
                    after: Box::new(after.get_step()),
                }
            }
        }
    }

    pub fn scale_step(&mut self, scaling: f64) {
        match self {
            ConstRefStep::Fixed { dr } => dr.scale(scaling),
            ConstRefStep::LocalWavelength {
                dr_min,
                dr_max,
                wave_ratio,
            } => {
                dr_min.scale(scaling);
                dr_max.scale(scaling);
                *wave_ratio /= scaling
            }
            ConstRefStep::Transitioned {
                transition_point: _,
                before,
                after,
            } => {
                before.scale_step(scaling);
                after.scale_step(scaling);
            }
        }
    }
}

/// The choice of the step for methods with a linear reference potential.
#[derive(Clone, Debug, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum LinearRefStep {
    /// Steps of the same length.
    Fixed {
        /// The length of a step.
        dr: Scalar<Length>,
    },
    /// The longest steps with an estimated error within `tolerance`; a step is at most twice as
    /// long as the previous one.
    ErrorEstimated {
        /// The shortest step, also the first one.
        dr_min: Scalar<Length>,
        /// The longest step.
        dr_max: Scalar<Length>,
        /// The allowed phase error per radian of phase.
        #[serde(default = "default_tolerance_linear_ref")]
        tolerance: f64,
        /// Whether to shorten the steps towards short distances, where the potential steepens
        /// faster than the error estimate, taken from the previous step, can follow.
        #[serde(default = "default_damp_towards_origin")]
        damp_towards_origin: bool,
    },
    /// Different steps below and above a distance.
    Transitioned {
        /// The distance where the choice of the step changes.
        transition_point: Scalar<Length>,
        /// The steps at distances below `transition_point`.
        before: Box<LinearRefStep>,
        /// The steps at distances from `transition_point` on.
        after: Box<LinearRefStep>,
    },
}

fn default_tolerance_linear_ref() -> f64 {
    1e-6
}
fn default_damp_towards_origin() -> bool {
    true
}

impl LinearRefStep {
    pub fn get_step(&self) -> LinearRefStepStrat {
        match self {
            LinearRefStep::Fixed { dr } => {
                let converter = atomic_units::units_converter();

                LinearRefStepStrat::Fixed {
                    dr: converter.scalar_value(dr),
                }
            }
            LinearRefStep::ErrorEstimated {
                dr_min,
                dr_max,
                tolerance,
                damp_towards_origin,
            } => {
                let converter = atomic_units::units_converter();
                let dr_min = converter.scalar_value(dr_min);
                let dr_max = converter.scalar_value(dr_max);

                LinearRefStepStrat::ErrorEstimated {
                    tolerance: *tolerance,
                    dr_min,
                    dr_max,
                    damp_towards_origin: *damp_towards_origin,
                }
            }
            LinearRefStep::Transitioned {
                transition_point,
                before,
                after,
            } => {
                let converter = atomic_units::units_converter();
                let transition_point = converter.scalar_value(transition_point);

                LinearRefStepStrat::Transitioned {
                    transition_point,
                    before: Box::new(before.get_step()),
                    after: Box::new(after.get_step()),
                }
            }
        }
    }

    pub fn scale_step(&mut self, scaling: f64) {
        match self {
            Self::Fixed { dr } => dr.scale(scaling),
            Self::ErrorEstimated {
                dr_min,
                dr_max,
                tolerance,
                damp_towards_origin: _,
            } => {
                dr_min.scale(scaling);
                dr_max.scale(scaling);

                // the curvature error grows as `h³`, so the steps it limits scale by `scaling`;
                // the coupling error grows as `h²`, so the steps it limits scale by
                // `scaling^(3/2)`
                *tolerance *= scaling.powi(3)
            }
            Self::Transitioned {
                transition_point: _,
                before,
                after,
            } => {
                before.scale_step(scaling);
                after.scale_step(scaling);
            }
        }
    }
}

/// The condition on the solution where a propagation starts.
#[derive(Clone, Debug, Default, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
#[schemars(deny_unknown_fields)]
pub enum Boundary {
    /// The solution that vanishes in the classically forbidden region where the propagation starts,
    /// by the WKB approximation.
    #[default]
    VanishingWkb,
    /// Given values, the same for all channels.
    Set {
        /// The value of the solution.
        value: Scalar<Power<Length, -1, 2>>,
        /// The radial derivative of the solution.
        derivative: Scalar<Power<Length, -3, 2>>,
    },
}

impl Boundary {
    /// Returns the condition in atomic units.
    pub fn condition(&self) -> BoundaryCondition {
        match self {
            Boundary::VanishingWkb => BoundaryCondition::VanishingWkb,
            Boundary::Set { value, derivative } => {
                let converter = atomic_units::units_converter();

                BoundaryCondition::Set {
                    value: converter.scalar_value(value),
                    derivative: converter.scalar_value(derivative),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::{
        Float64Type,
        UInt32Type,
    };
    use coupled_chan::asymptotic::AsymptoticChannel;
    use hilbert_space::faer::Mat;
    use serde_json::json;

    use super::*;
    use crate::record::test_utils::{
        complex_tensor,
        record_batch,
    };
    use crate::toy::{
        Params,
        single,
        toy,
    };

    #[test]
    fn test_record() {
        let channel = |index, l, threshold: f64| AsymptoticChannel {
            index,
            state: index,
            l,
            threshold,
            momentum: (3.0 - threshold).sqrt(),
            is_open: true,
        };
        // elements that differ between rows, columns, and real and imaginary parts, to fix the
        // order in the tensors
        let element = |i: usize, j: usize| c64::new((i + 10 * j) as f64, 0.5);
        let mut data = ScatteringData {
            s_matrix: SMatrix::new(Mat::from_fn(2, 2, element), vec![channel(0, 2, -1.0), channel(3, 0, 2.0)], 1),
            total_energy: 3.0,
            red_mass: 0.5,
            states: None,
        };
        let elastic = record_batch(&data);
        assert!(elastic["s_0_matrix"].is_null(0));
        assert!(elastic["channel_fields"].is_null(0) && elastic["exchange_factor"].is_null(0));

        data.s_matrix = data.s_matrix.with_short_range(Mat::from_fn(1, 2, element));
        assert!(record_batch(&data)["s_00_matrix"].is_null(0));

        let reflection = Mat::from_fn(1, 1, |_, _| c64::new(7.0, 0.5));
        data.s_matrix = data.s_matrix.with_short_range_reflection(reflection);
        let row = record_batch(&data);
        let elements = |x: [f64; 4]| x.map(|re| [re, 0.5]).to_vec();
        assert_eq!(
            complex_tensor(&row, "s_matrix"),
            (elements([0.0, 10.0, 1.0, 11.0]), vec![2, 2])
        );
        assert_eq!(
            complex_tensor(&row, "s_0_matrix"),
            (elements([0.0, 10.0, 1.0, 11.0])[..2].to_vec(), vec![1, 2])
        );
        assert_eq!(complex_tensor(&row, "s_00_matrix"), (vec![[7.0, 0.5]], vec![1, 1]));
        assert_eq!(row["total_energy"].as_primitive::<Float64Type>().value(0), 3.0);
        assert_eq!(row["reduced_mass"].as_primitive::<Float64Type>().value(0), 0.5);
        assert_eq!(row["entrance_channel"].as_primitive::<UInt32Type>().value(0), 1);

        let channels = row["channels"].as_list::<i32>().value(0);
        let channels = channels.as_struct();
        let numbers = |name: &str| channels[name].as_primitive::<UInt32Type>().values().to_vec();
        let floats = |name: &str| channels[name].as_primitive::<Float64Type>().values().to_vec();
        assert_eq!([numbers("index"), numbers("state"), numbers("l")], [[0, 3], [0, 3], [2, 0]]);
        assert_eq!([floats("threshold"), floats("momentum")], [[-1.0, 2.0], [2.0, 1.0]]);
        assert!(
            ["mixed", "degeneracy", "label", "levels"]
                .iter()
                .all(|x| channels[*x].null_count() == 2)
        );
    }

    /// The exchange factor is that of the prepared state in the entrance channel, which has no
    /// name.
    #[test]
    fn test_prepared_entrance() {
        let params = Params {
            prepared: true,
            ..Default::default()
        };
        let states = toy(params, Default::default()).system.asymptotic_states();
        let channel = |index| AsymptoticChannel {
            index,
            state: index,
            l: 1,
            threshold: 0.0,
            momentum: 1.0,
            is_open: true,
        };

        // the prepared states are the channels 0 and 3
        for (entrance, exchange_factor) in [(0, None), (1, Some(2))] {
            let data = ScatteringData {
                s_matrix: SMatrix::new(Mat::identity(2, 2), vec![channel(2), channel(3)], entrance),
                total_energy: 0.5,
                red_mass: 1.0,
                states: Some(Arc::clone(&states)),
            };
            let row = record_batch(&data);

            let factors = row["exchange_factor"].as_primitive::<UInt32Type>();
            assert_eq!(factors.iter().next().unwrap(), exchange_factor);
            assert!(row["channel_fields"].is_null(0));
        }
    }

    #[test]
    fn test_grid_point_errors() {
        let params = Params {
            depth: 0.0,
            ..Default::default()
        };
        let mut system = toy(params, Default::default()).system;
        let mut message = |entrance: usize, energy: f64, r_min: f64| {
            let mut input = serde_json::from_value(json!({
                "entrance": entrance,
                "energy": [energy, "au"],
                "r_min": [r_min, "bohr"],
                "r_max": [8.0, "bohr"],
                "propagator": { "type": "johnson_log_deriv", "step": { "type": "fixed", "dr": [2e-3, "bohr"] } }
            }))
            .unwrap();

            single(ScatteringCalc.calculate(&mut system, &mut input))
                .unwrap_err()
                .to_string()
        };

        assert!(message(6, 0.1, 3.0).contains("entrance channel 6 out of range"));
        assert!(message(0, -0.1, 3.0).contains("closed entrance channel"));
        assert!(message(0, 0.1, 9.0).contains("expected r_min < r_max"));
        assert!(message(0, 0.1, 3.0).contains("locally open channels at r_min"));
    }
}
