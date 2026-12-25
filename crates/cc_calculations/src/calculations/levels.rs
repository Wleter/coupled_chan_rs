use anyhow::Result;
use cc_dataset::arrow_array::ArrayRef;
use cc_dataset::arrow_schema::DataType;
use cc_dataset::list_type;
use cc_system::System;

use crate::dependence::SingleCalc;
use crate::record::{
    Record,
    float_list_row,
};

/// Energies in atomic units, as a [`Record`] the list `energies`.
#[derive(Clone, Debug)]
pub struct EnergyLevelsData(pub Vec<f64>);

impl Record for EnergyLevelsData {
    fn columns() -> Vec<(&'static str, DataType)> {
        vec![("energies", list_type(DataType::Float64))]
    }

    fn row(&self) -> Vec<ArrayRef> {
        vec![float_list_row(Some(self.0.iter().copied()))]
    }
}

/// The eigenvalues of the asymptotic Hamiltonian, block by block.
pub struct EnergyLevelsCalc;

impl<I> SingleCalc<I> for EnergyLevelsCalc {
    type Input = ();
    type Data = EnergyLevelsData;

    fn calculate(&self, system: &mut System<I>, _input: &mut ()) -> impl IntoIterator<Item = Result<EnergyLevelsData>> {
        [Ok(EnergyLevelsData(
            system.asymptotic_states().eigenstates.levels.asymptote.clone(),
        ))]
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::toy::{
        default_toy,
        single,
    };

    #[test]
    fn test_energy_levels() {
        let mut toy = default_toy();
        let levels = single(EnergyLevelsCalc.calculate(&mut toy.system, &mut ())).unwrap();

        // blocks l = 0, 1: B (l + 1) + mixing · {-√2, 0, √2}
        let expected: Vec<f64> = [1.0, 2.0]
            .into_iter()
            .flat_map(|rotation| [-SQRT_2, 0.0, SQRT_2].map(|flip| 2.0 * rotation + 0.25 * flip))
            .collect();
        assert_approx_eq!(iter => levels.0, expected, 1e-14);
    }
}
