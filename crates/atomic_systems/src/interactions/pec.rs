use std::collections::HashMap;

use cc_system::hamiltonian_spec::PotentialSpec;
use cc_system::parameters::{
    ParamIds,
    ParameterRegistry,
    TypedParamId,
};
use cc_system::{
    Operator,
    param_ids,
};
use coupled_chan::DynInteraction;
use hilbert_space::space::BasisElementsRef;
use serde::Deserialize;
use spin_algebra::half_integer::HalfU32;

use crate::interactions::{
    Interactions,
    SpinConfiguration,
};

#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PecPolarizations(pub HashMap<SpinConfiguration, Interactions>);

impl PecPolarizations {
    /// Returns the curve of total spin `s_tot`, scaled by its scaling in `scalings` (none if it
    /// has none), or `None` if there is no curve of `s_tot`.
    pub fn scaled_curve(&self, s_tot: HalfU32, scalings: &PecPolarizationScalings) -> Option<DynInteraction> {
        let configuration = SpinConfiguration::Spin(s_tot);
        let interaction = self.0.get(&configuration)?;
        let scaling = scalings.0.get(&configuration).copied().unwrap_or_default();

        Some(interaction.scaled_interactions(scaling))
    }
}

pub struct PecPolarizationSpec<Mask>
where
    Mask: Fn(BasisElementsRef) -> Operator,
{
    pub s_tot: HalfU32,
    pub pecs: TypedParamId<PecPolarizations>,
    pub scalings: TypedParamId<PecPolarizationScalings>,
    pub masking: Mask,
}

impl<Mask> PotentialSpec for PecPolarizationSpec<Mask>
where
    Mask: Fn(BasisElementsRef) -> Operator + Send + Sync,
{
    fn build_params(&self) -> ParamIds {
        param_ids![]
    }

    fn coupling_masking(&self, elements: BasisElementsRef, _params: &ParameterRegistry) -> Operator {
        (self.masking)(elements)
    }

    fn curve_params(&self) -> ParamIds {
        param_ids![self.pecs.vanish(), self.scalings.vanish()]
    }

    fn curve(&self, params: &ParameterRegistry) -> DynInteraction {
        params
            .get(self.pecs)
            .scaled_curve(self.s_tot, params.get(self.scalings))
            .unwrap_or_else(|| panic!("input does not have PEC for S_tot = {}", self.s_tot))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PecPolarizationScalings(pub HashMap<SpinConfiguration, PecScaling>);

impl PecPolarizationScalings {
    /// Sets the scaling of the type of `scaling` to its value, for its configuration if it has
    /// one and for every configuration of `pecs` otherwise; the other scaling types keep their
    /// values.
    pub fn apply(&mut self, scaling: &PecPolarizationScaling, pecs: &PecPolarizations) {
        let configurations: Vec<SpinConfiguration> = match scaling.configuration {
            Some(configuration) => vec![configuration],
            None => pecs.0.keys().copied().collect(),
        };

        for configuration in configurations {
            self.0
                .entry(configuration)
                .and_modify(|s| s.modify(scaling.scaling, scaling.scaling_type))
                .or_insert_with(|| PecScaling::new(scaling.scaling, scaling.scaling_type));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ScalingValue(pub f64);

impl ScalingValue {
    pub fn one() -> Self {
        Self::default()
    }
}

impl Default for ScalingValue {
    fn default() -> Self {
        Self(1.0)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
pub enum PecScalingType {
    #[default]
    Full,
    ShortRange,
    LongRange,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct PecScaling {
    pub short_range: ScalingValue,
    pub long_range: ScalingValue,
    pub full: ScalingValue,
}

impl PecScaling {
    pub fn new(value: f64, scaling_type: PecScalingType) -> Self {
        match scaling_type {
            PecScalingType::Full => Self {
                full: ScalingValue(value),
                ..Default::default()
            },
            PecScalingType::ShortRange => Self {
                short_range: ScalingValue(value),
                ..Default::default()
            },
            PecScalingType::LongRange => Self {
                long_range: ScalingValue(value),
                ..Default::default()
            },
        }
    }

    pub fn modify(&mut self, value: f64, scaling_type: PecScalingType) {
        match scaling_type {
            PecScalingType::Full => self.full.0 = value,
            PecScalingType::ShortRange => self.short_range.0 = value,
            PecScalingType::LongRange => self.long_range.0 = value,
        }
    }

    pub fn prod_mut(&mut self, other: Self) {
        self.full.0 *= other.full.0;
        self.short_range.0 *= other.short_range.0;
        self.long_range.0 *= other.long_range.0;
    }
}

/// A new value `scaling` of the scaling type `scaling_type` of a [`PecScaling`] (see
/// [`PecScaling::modify`]).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct PecScalingChange {
    pub scaling: f64,
    #[serde(default)]
    pub scaling_type: PecScalingType,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct PecPolarizationScaling {
    pub scaling: f64,
    #[serde(default)]
    pub scaling_type: PecScalingType,
    #[serde(default)]
    pub configuration: Option<SpinConfiguration>,
}
