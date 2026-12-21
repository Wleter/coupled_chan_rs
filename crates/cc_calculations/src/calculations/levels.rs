use anyhow::Result;
use cc_system::System;
use serde::Serialize;

use crate::dependence::SingleCalc;

#[derive(Clone, Debug, Serialize)]
pub struct EnergyLevelsData(pub Vec<f64>);

/// The eigenvalues of the asymptotic Hamiltonian, block by block.
pub struct EnergyLevelsCalc;

impl<I> SingleCalc<I> for EnergyLevelsCalc {
    type Input = ();
    type Data = EnergyLevelsData;

    fn calculate(&self, system: &mut System<I>, _input: &mut ()) -> impl IntoIterator<Item = Result<EnergyLevelsData>> {
        [Ok(EnergyLevelsData(system.asymptotic().diagonalized().0.asymptote))]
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
