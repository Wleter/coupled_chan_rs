use std::sync::Arc;

use anyhow::Result;
use cc_dataset::arrow_array::{
    ArrayRef,
    Float64Array,
    StructArray,
    UInt32Array,
    new_null_array,
};
use cc_dataset::arrow_schema::{
    DataType,
    Field,
    Fields,
};
use cc_dataset::{
    list_row,
    list_type,
};
use cc_system::System;
use coupled_chan::asymptotic::AsymptoticChannel;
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
use hilbert_space::faer::{
    MatRef,
    c64,
};
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};
use unit_systems::quantities::{
    Power,
    Scalar,
};

use crate::calculations::collision_w_matrix;
use crate::dataset::Record;
use crate::dependence::SingleCalc;
use crate::modifier::{
    ModifierRecipe,
    ModifierRegistry,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ScatteringCalcInput {
    pub entrance: usize,
    pub energy: Scalar<Energy>,

    #[serde(default)]
    pub boundary: Boundary,
    pub r_min: Scalar<Length>,
    pub r_max: Scalar<Length>,

    #[serde(flatten)]
    pub propagator: TwoSegmentPropagator,
}

impl ScatteringCalcInput {
    pub fn scattering(&self, w_matrix: &CollisionWMatrix<impl RCoupling>) -> ScatteringData {
        let converter = atomic_units::units_converter();
        let r_min = converter.scalar_value(&self.r_min);
        let r_max = converter.scalar_value(&self.r_max);

        assert!(r_min < r_max, "Expected r_min < r_max");

        let mut mat = Matrix::zeros(w_matrix.size(), w_matrix.size());
        w_matrix.value_inplace(r_min, &mut mat);
        let values = mat
            .self_adjoint_eigenvalues(hilbert_space::faer::Side::Lower)
            .expect("Could not diagonalize w_matrix at r_min");

        for v in values {
            assert!(
                v < 0.0,
                "Locally open channels at the r_min = {:?} of scattering calculation",
                self.r_min
            );
        }

        let boundary = self
            .boundary
            .condition()
            .multi_channel_boundary(r_min, Direction::Outwards, w_matrix);
        let sol = self.propagator.propagate_to(&self.r_max, boundary, w_matrix);

        ScatteringData::new(SMatrix::from_log_deriv(&sol, w_matrix), w_matrix.asymptote())
    }
}

/// The S matrix of a collision, propagated outwards from `r_min`, where all channels must be
/// locally closed.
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
        let w_matrix = collision_w_matrix(system, energy, input.entrance);

        [Ok(input.scattering(&w_matrix))]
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
/// - `channels`: a list of the open channels ([`AsymptoticChannel`]) with their `index`, `state`,
///   `l`, `threshold` and `momentum`;
/// - `entrance_channel`: position of the entrance channel in `channels`;
/// - `s_matrix`: the elements `S_ij` from channel `j` to `i`, row by row, each as its real and
///   imaginary part;
/// - `s_0_matrix`: the elements of [`SMatrix::short_range`] in the same form, with one column per
///   open channel, or null for a calculation without absorption;
/// - `flux_defect`: [`SMatrix::flux_defect`].
#[derive(Debug, Clone)]
pub struct ScatteringData {
    pub s_matrix: SMatrix,
    pub total_energy: f64,
    pub red_mass: f64,
}

impl ScatteringData {
    /// Creates the data of `s_matrix` calculated with the channels of `asymptote`.
    pub fn new(s_matrix: SMatrix, asymptote: &Asymptote) -> Self {
        Self {
            s_matrix,
            total_energy: asymptote.energy,
            red_mass: asymptote.system_params().mass,
        }
    }
}

impl Record for ScatteringData {
    fn columns() -> Vec<(&'static str, DataType)> {
        vec![
            ("total_energy", DataType::Float64),
            ("reduced_mass", DataType::Float64),
            ("channels", list_type(DataType::Struct(channel_fields()))),
            ("entrance_channel", DataType::UInt32),
            ("s_matrix", list_type(DataType::Float64)),
            ("s_0_matrix", list_type(DataType::Float64)),
            ("flux_defect", DataType::Float64),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let float = |x: f64| Arc::new(Float64Array::from(vec![x])) as ArrayRef;
        let s_matrix = &self.s_matrix;

        let channels = s_matrix.channels();
        let numbers = |number: fn(&AsymptoticChannel) -> u32| {
            Arc::new(UInt32Array::from_iter_values(channels.iter().map(number))) as ArrayRef
        };
        let floats = |number: fn(&AsymptoticChannel) -> f64| {
            Arc::new(Float64Array::from_iter_values(channels.iter().map(number))) as ArrayRef
        };
        let channels = StructArray::new(
            channel_fields(),
            vec![
                numbers(|x| x.index as u32),
                numbers(|x| x.state as u32),
                numbers(|x| x.l),
                floats(|x| x.threshold),
                floats(|x| x.momentum),
            ],
            None,
        );

        vec![
            float(self.total_energy),
            float(self.red_mass),
            list_row(Arc::new(channels)),
            Arc::new(UInt32Array::from(vec![s_matrix.entrance_number() as u32])),
            matrix_row(s_matrix.s_matrix()),
            (s_matrix.short_range()).map_or_else(|| new_null_array(&list_type(DataType::Float64), 1), matrix_row),
            float(s_matrix.flux_defect()),
        ]
    }
}

/// Returns the fields of a channel in the column `channels` of [`ScatteringData`].
fn channel_fields() -> Fields {
    Fields::from(vec![
        Field::new("index", DataType::UInt32, false),
        Field::new("state", DataType::UInt32, false),
        Field::new("l", DataType::UInt32, false),
        Field::new("threshold", DataType::Float64, false),
        Field::new("momentum", DataType::Float64, false),
    ])
}

/// Returns the list of the elements of `mat`, row by row, each as its real and imaginary part.
fn matrix_row(mat: MatRef<c64>) -> ArrayRef {
    let elements = mat.row_iter().flat_map(|row| row.iter().flat_map(|x| [x.re, x.im]));

    list_row(Arc::new(Float64Array::from_iter_values(elements)))
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
#[schemars(deny_unknown_fields)]
pub enum CoupledChanPropagator {
    JohnsonLogDeriv { step: ConstRefStep },
    ManolopoulosLogDeriv { step: ConstRefStep },
    QuasiAdiabaticLogDeriv { step: ConstRefStep },
    AiryLogDeriv { step: LinearRefStep },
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
    pub propagator: CoupledChanPropagator,

    #[serde(default)]
    pub segment_change: Option<Scalar<Length>>,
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

#[derive(Clone, Debug, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum ConstRefStep {
    Fixed {
        dr: Scalar<Length>,
    },
    LocalWavelength {
        dr_min: Scalar<Length>,
        dr_max: Scalar<Length>,
        wave_ratio: f64,
    },
    Transitioned {
        transition_point: Scalar<Length>,
        before: Box<ConstRefStep>,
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

#[derive(Clone, Debug, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum LinearRefStep {
    Fixed {
        dr: Scalar<Length>,
    },
    ErrorEstimated {
        dr_min: Scalar<Length>,
        dr_max: Scalar<Length>,
        /// See `LinearRefStepStrat::ErrorEstimated`.
        #[serde(default = "default_tolerance_linear_ref")]
        tolerance: f64,
        /// See `LinearRefStepStrat::ErrorEstimated`.
        #[serde(default = "default_damp_towards_origin")]
        damp_towards_origin: bool,
    },
    Transitioned {
        transition_point: Scalar<Length>,
        before: Box<LinearRefStep>,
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

#[derive(Clone, Debug, Default, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
#[schemars(deny_unknown_fields)]
pub enum Boundary {
    #[default]
    VanishingWkb,
    Set {
        value: Scalar<Power<Length, -1, 2>>,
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
    use cc_dataset::arrow_array::RecordBatch;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::{
        Float64Type,
        UInt32Type,
    };
    use cc_dataset::arrow_schema::Schema;
    use hilbert_space::faer::Mat;

    use super::*;

    /// Returns the row of `data` with the types given by its columns.
    fn row(data: &ScatteringData) -> RecordBatch {
        let columns: Vec<_> = (ScatteringData::columns().into_iter())
            .map(|(name, data_type)| Field::new(name, data_type, true))
            .collect();

        RecordBatch::try_new(Arc::new(Schema::new(columns)), data.row()).unwrap()
    }

    fn list(row: &RecordBatch, name: &str) -> Vec<f64> {
        row[name]
            .as_list::<i32>()
            .value(0)
            .as_primitive::<Float64Type>()
            .values()
            .to_vec()
    }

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
        // order in the lists
        let element = |i: usize, j: usize| c64::new((i + 10 * j) as f64, 0.5);
        let mut data = ScatteringData {
            s_matrix: SMatrix::new(Mat::from_fn(2, 2, element), vec![channel(0, 2, -1.0), channel(3, 0, 2.0)], 1),
            total_energy: 3.0,
            red_mass: 0.5,
        };
        let elastic = row(&data);
        assert!(elastic["s_0_matrix"].is_null(0));

        data.s_matrix = data.s_matrix.with_short_range(Mat::from_fn(1, 2, element));
        let row = row(&data);
        assert_eq!(list(&row, "s_matrix"), [0.0, 0.5, 10.0, 0.5, 1.0, 0.5, 11.0, 0.5]);
        assert_eq!(list(&row, "s_0_matrix"), [0.0, 0.5, 10.0, 0.5]);
        assert_eq!(row["total_energy"].as_primitive::<Float64Type>().value(0), 3.0);
        assert_eq!(row["reduced_mass"].as_primitive::<Float64Type>().value(0), 0.5);
        assert_eq!(row["entrance_channel"].as_primitive::<UInt32Type>().value(0), 1);

        let channels = row["channels"].as_list::<i32>().value(0);
        let channels = channels.as_struct();
        let numbers = |name: &str| channels[name].as_primitive::<UInt32Type>().values().to_vec();
        let floats = |name: &str| channels[name].as_primitive::<Float64Type>().values().to_vec();
        assert_eq!([numbers("index"), numbers("state"), numbers("l")], [[0, 3], [0, 3], [2, 0]]);
        assert_eq!([floats("threshold"), floats("momentum")], [[-1.0, 2.0], [2.0, 1.0]]);
    }
}
