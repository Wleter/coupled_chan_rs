use std::collections::HashMap;

use coupled_chan::DynInteraction;
use serde::Deserialize;
use spin_algebra::half_integer::HalfU32;

use crate::interactions::{
    Interactions,
    SpinConfiguration,
};

/// The potential curves of the total electronic spins, under the keys `singlet`, `doublet`,
/// `triplet`, up to `decet`.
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

/// The scalings of the potential curves of the total electronic spins, under the keys `singlet`,
/// `doublet`, `triplet`, up to `decet`; curves without one are not scaled.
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

/// A factor that scales a part of a potential, 1 by default.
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

/// The part of a potential curve that is scaled, see [`PecScaling`].
#[derive(Clone, Copy, Default, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
pub enum PecScalingType {
    #[default]
    Full,
    ShortRange,
    LongRange,
}

/// The scaling factors of a potential curve. Analytic and spline curves have only the full scaling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct PecScaling {
    /// factor of the short-range part, which keeps the long-range one: the well depth of a
    /// Lennard-Jones or Morse/long-range potential, the near curve of a transition
    pub short_range: ScalingValue,
    /// factor of the long-range part: `C_6` of a Lennard-Jones potential, the tail of a
    /// Morse/long-range one, the far curve of a transition
    pub long_range: ScalingValue,
    /// factor of the whole curve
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
#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PecScalingChange {
    /// scaling factor
    pub scaling: f64,
    /// part of the curve that is scaled, by default the whole curve
    #[serde(default)]
    pub scaling_type: PecScalingType,
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PecPolarizationScaling {
    /// scaling factor
    pub scaling: f64,
    /// part of the curves that is scaled, by default the whole curves
    #[serde(default)]
    pub scaling_type: PecScalingType,
    /// total electronic spin of the scaled curve, all curves if absent
    #[serde(default)]
    pub configuration: Option<SpinConfiguration>,
}
