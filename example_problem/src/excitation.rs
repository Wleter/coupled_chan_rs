//! `excitation scan`: the energies of the states of the atom relative to one of them, e.g. to the
//! ground state.
//!
//! It is a calculation of this project, besides the standard ones. The file follows the steps of
//! defining a calculation:
//!
//! 1. the input, which is read from an input file;
//! 2. the result, which is saved;
//! 3. the calculation, from the system and the input to the result;
//! 4. the modifiers: which values of the input can be scanned.
//!
//! The problem adds it to its calculations in `Problem::calculations`.

use anyhow::{
    Result,
    anyhow,
};
use coupled_chan_rs::cc_calculations::{
    Record,
    SingleCalc,
};
use coupled_chan_rs::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

// Step 1: the input.

/// The state that the energies are relative to.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ExcitationInput {
    /// index of the reference state, 0 is the state of the lowest energy
    pub reference: usize,
}

// Step 2: the result.
//
// `Record` makes each field a column of the dataset. Numbers are saved in atomic units; `quantity`
// lets a reader of the dataset convert them to other units.

/// The energies of all states relative to the reference state, in ascending order.
#[derive(Clone, Debug, Record)]
pub struct ExcitationData {
    #[record(quantity = Energy)]
    pub excitation_energies: Vec<f64>,
}

// Step 3: the calculation.
//
// It is done at one point. `DependenceCalc`, which the problem wraps it in, repeats it over a grid
// and saves the results. Nothing in it depends on the inputs `I` of the system, so it can be used
// for other problems too.

/// The energies of the states at infinite distance relative to a reference state.
pub struct ExcitationCalc;

impl<I> SingleCalc<I> for ExcitationCalc {
    type Input = ExcitationInput;
    type Data = ExcitationData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ExcitationInput,
    ) -> impl IntoIterator<Item = Result<ExcitationData>> {
        // the energies of the states without the potential
        let states = system.asymptotic_states();
        let mut energies = states.eigenstates.levels.asymptote.clone();
        // they are in ascending order only among states with the same partial wave
        energies.sort_by(f64::total_cmp);

        // an error is saved instead of the result, and the other points of a grid are calculated
        let result = match energies.get(input.reference) {
            Some(reference) => Ok(ExcitationData {
                excitation_energies: energies.iter().map(|energy| energy - reference).collect(),
            }),
            None => Err(anyhow!(
                "there is no reference state {}, the number of states is {}",
                input.reference,
                energies.len()
            )),
        };

        // a calculation can have many results, e.g. all bound states in a range; this one has one
        [result]
    }
}

// Step 4: the modifiers.

/// Values of the input that can be scanned. The problem adds its own parameters.
pub fn excitation_mods<I: 'static>() -> ModifierRegistry<I, ExcitationInput> {
    ModifierRegistry::new().with(
        "reference",
        ModifierRecipe::set_calc(|input: &mut ExcitationInput, reference: &usize| input.reference = *reference),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::tests::system;

    /// Returns the result for the `2P` atom without a field.
    fn excitation(reference: usize) -> Result<ExcitationData> {
        let mut results = ExcitationCalc
            .calculate(&mut system(None, 0.0), &mut ExcitationInput { reference })
            .into_iter()
            .collect::<Vec<_>>();
        assert_eq!(results.len(), 1);

        results.remove(0)
    }

    /// The six states are numbered from 0.
    #[test]
    fn test_missing_reference() {
        assert!(excitation(5).is_ok());

        let error = excitation(6).unwrap_err().to_string();
        assert_eq!(error, "there is no reference state 6, the number of states is 6");
    }
}
