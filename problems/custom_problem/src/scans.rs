//! The modifiers of single factors and potential scalings, chosen by name.

use anyhow::Result;
use coupled_chan_rs::atomic_systems::interactions::pec::PecScalingChange;
use coupled_chan_rs::cc_calculations::GridValue;
use coupled_chan_rs::cc_system::SystemInputs;
use coupled_chan_rs::prelude::*;
use serde::Deserialize;
use serde_json::Number;

use crate::CustomInputs;

/// A new value of one of the factors.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FactorChange {
    /// name of the factor
    pub name: Box<str>,
    /// value of the factor
    pub value: f64,
}

/// The number is the value of the factor; setting it keeps the name.
impl GridValue for FactorChange {
    /// The name of the factor.
    fn part(&self) -> Option<String> {
        Some(self.name.to_string())
    }

    fn to_number(&self) -> Result<Number> {
        self.value.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.value.set_number(number)
    }
}

/// A new scaling of the potential of one of the interactions.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PotentialScalingChange {
    /// name of the interaction
    pub interaction: Box<str>,
    #[serde(flatten)]
    pub change: PecScalingChange,
}

/// The number is the scaling factor; setting it keeps the interaction and the scaled part.
impl GridValue for PotentialScalingChange {
    /// The name of the interaction and the scaled part of its curve, unless it is the whole curve.
    fn part(&self) -> Option<String> {
        Some(match self.change.part() {
            Some(scaling_type) => format!("{}, {scaling_type}", self.interaction),
            None => self.interaction.to_string(),
        })
    }

    fn to_number(&self) -> Result<Number> {
        self.change.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.change.set_number(number)
    }
}

/// Returns the recipe of the modifier `factor`, which sets one of the factors.
///
/// The modifier panics if the input has no factor of its name.
pub(crate) fn factor<C: 'static>() -> ModifierRecipe<CustomInputs, C> {
    ModifierRecipe::new(|change: &FactorChange, inputs: &mut SystemInputs<'_, CustomInputs>, _| {
        let factors = inputs.handles().params.factors;
        inputs.update(factors, |factors| {
            let names: Vec<_> = factors.keys().cloned().collect();
            let factor = (factors.get_mut(&change.name))
                .unwrap_or_else(|| panic!("no factor {} to scan, there are {names:?}", change.name));

            *factor = change.value;
        })
    })
}

/// Returns the recipe of the modifier `potential_scaling`, which changes one scaling type of the
/// potential of one of the interactions.
///
/// The modifier panics if the input has no interaction of its name.
pub(crate) fn potential_scaling<C: 'static>() -> ModifierRecipe<CustomInputs, C> {
    ModifierRecipe::new(
        |scaling: &PotentialScalingChange, inputs: &mut SystemInputs<'_, CustomInputs>, _| {
            let PotentialScalingChange { interaction, change } = scaling;
            let params = inputs.handles().params;

            let interactions = inputs.get(params.interactions);
            let names: Vec<_> = interactions.iter().map(|term| &term.name).collect();
            assert!(
                names.contains(&interaction),
                "no interaction {interaction} to scale, there are {names:?}"
            );

            inputs.update(params.scalings, |scalings| {
                (scalings.entry(interaction.clone()).or_default()).modify(change.scaling, change.scaling_type)
            })
        },
    )
}
