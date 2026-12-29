use anyhow::Result;
use cc_system::System;
use coupled_chan::multi_channel::WMatrix;
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;

use crate::calculations::collision_w_matrix;
use crate::calculations::entrance::Entrance;
use crate::calculations::levels::EnergyLevelsData;
use crate::dependence::SingleCalc;
use crate::modifier::{
    ModifierRecipe,
    ModifierRegistry,
};

#[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct AdiabatsInput {
    /// The distance at which the adiabats are calculated, usually set by the grid.
    pub distance: Scalar<Length>,
    /// The channel whose threshold is the zero of energy; without it the energies are absolute.
    pub entrance: Option<Entrance>,
}

/// The adiabatic energies at a distance: the eigenvalues of the Hamiltonian without the radial
/// kinetic energy, `-W(r) / 2μ`, measured from the threshold of the entrance channel if one is
/// given and from zero otherwise.
pub struct AdiabatsCalc;

impl<I> SingleCalc<I> for AdiabatsCalc {
    type Input = AdiabatsInput;
    type Data = EnergyLevelsData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut AdiabatsInput,
    ) -> impl IntoIterator<Item = Result<EnergyLevelsData>> {
        let converter = atomic_units::units_converter();

        let entrance = input.entrance.clone().unwrap_or_default();
        let adiabats = collision_w_matrix(system, 0.0, &entrance).and_then(|mut w_matrix| {
            if input.entrance.is_none() {
                w_matrix.asymptote.energy = 0.0;
            }

            let mut values = w_matrix.id().clone();
            w_matrix.value_inplace(converter.scalar_value(&input.distance), &mut values);

            (-values / (2.0 * system.red_mass()))
                .self_adjoint_eigenvalues(hilbert_space::faer::Side::Lower)
                .map_err(|err| anyhow::anyhow!("could not diagonalize adiabats: {err:?}"))
        });

        [adiabats.map(|energies| EnergyLevelsData { energies })]
    }
}

/// Modifiers of the adiabats input: `distance`.
pub fn adiabats_mods<I: 'static>() -> ModifierRegistry<I, AdiabatsInput> {
    ModifierRegistry::new().with(
        "distance",
        ModifierRecipe::set_calc(|c: &mut AdiabatsInput, d: &Scalar<Length>| c.distance = d.clone()),
    )
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use hilbert_space::faer::Side;
    use serde_json::json;

    use super::*;
    use crate::modifier::ModifierLookup;
    use crate::toy::{
        THRESHOLD,
        default_toy,
        effective_hamiltonian,
        single,
    };

    #[test]
    fn test_adiabats() {
        let mut toy = default_toy();
        let r = 1.5;
        let expected = effective_hamiltonian(&mut toy, r)
            .self_adjoint_eigenvalues(Side::Lower)
            .unwrap();

        let mut input = AdiabatsInput {
            distance: Scalar::new(r, Length, "bohr"),
            entrance: None,
        };
        let adiabats = single(AdiabatsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_approx_eq!(iter => adiabats.energies, expected, 1e-12);

        input.entrance = Some(0.into());
        let adiabats = single(AdiabatsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        let shifted: Vec<f64> = expected.iter().map(|e| e - THRESHOLD).collect();
        assert_approx_eq!(iter => adiabats.energies, shifted, 1e-12);
    }

    #[test]
    fn test_distance_mod() {
        let mut toy = default_toy();

        let mut input = AdiabatsInput::default();
        let modifier = adiabats_mods().create("distance", json!([2.0, "bohr"])).unwrap();
        modifier.apply(&mut toy.system.inputs_mut(), &mut input);
        assert_eq!(input.distance, Scalar::new(2.0, Length, "bohr"));
    }
}
