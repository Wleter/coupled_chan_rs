use anyhow::Result;
use cc_system::Coupling;
use cc_system::graph::System;
use coupled_chan::Interaction;
use coupled_chan::coupling::{
    AngularBlocks,
    Asymptote,
    CollisionParams,
    CollisionWMatrix,
};
use coupled_chan::multi_channel::WMatrix;
use serde::Serialize;
use serde::ser::SerializeMap;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::adiabats::AdiabatsInput;
use crate::calculations::hamiltonian_terms::{
    HamiltonianTermsInput,
    OperatorData,
};
use crate::calculations::levels::EnergyLevelsData;
use crate::calculations::scattering::{
    SMatrixData,
    ScatteringCalcInput,
};
use crate::graph::dependence::SingleCalc;
use crate::graph::modifier::{
    ModifierRecipe,
    ModifierRegistry,
};
use crate::problems::mat_as_nested_vec;

/// Returns the W matrix of `system` at the collision energy `energy` (atomic units) above the
/// threshold of the asymptotic channel `entrance`.
pub fn collision_w_matrix<I>(system: &mut System<I>, energy: f64, entrance: usize) -> CollisionWMatrix<Coupling> {
    let collision_params = CollisionParams {
        mass: system.red_mass(),
        energy,
        entrance,
    };
    let asymptote = Asymptote::new_angular_blocks(AngularBlocks::clone(&system.asymptotic()), collision_params);

    CollisionWMatrix::new(Coupling::clone(&system.coupling()), asymptote)
}

/// The eigenvalues of the asymptotic Hamiltonian, block by block.
pub struct EnergyLevelsCalc;

impl<I> SingleCalc<I> for EnergyLevelsCalc {
    type Input = ();
    type Data = EnergyLevelsData;

    fn calculate(&self, system: &mut System<I>, _input: &mut ()) -> impl IntoIterator<Item = Result<EnergyLevelsData>> {
        [Ok(EnergyLevelsData(system.asymptotic().diagonalized().0.asymptote))]
    }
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

        let mut w_matrix = collision_w_matrix(system, 0.0, input.entrance.unwrap_or_default());
        if input.entrance.is_none() {
            w_matrix.asymptote.energy = 0.0;
        }

        let mut values = w_matrix.id().clone();
        w_matrix.value_inplace(converter.scalar_value(&input.distance), &mut values);
        let adiabats = (-values / (2.0 * system.red_mass()))
            .self_adjoint_eigenvalues(hilbert_space::faer::Side::Lower)
            .map_err(|err| anyhow::anyhow!("could not diagonalize adiabats: {err:?}"));

        [adiabats.map(EnergyLevelsData)]
    }
}

/// Modifiers of the adiabats input: `distance`.
pub fn adiabats_mods<I: 'static>() -> ModifierRegistry<I, AdiabatsInput> {
    ModifierRegistry::new().with(
        "distance",
        ModifierRecipe::set_calc(|c: &mut AdiabatsInput, d: &Scalar<Length>| c.distance = d.clone()),
    )
}

/// The Hamiltonian terms: with a distance, the masking and the curve value of each radial term;
/// without it, the matrix and the factor of each asymptotic term. With a term name, only that
/// term.
pub struct HamiltonianTermsCalc;

/// Terms by name, serialized as a JSON object in the order of the system's terms.
#[derive(Clone, Debug)]
pub struct TermsData(pub Vec<(Box<str>, OperatorData)>);

impl Serialize for TermsData {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, data) in &self.0 {
            map.serialize_entry(name, data)?;
        }

        map.end()
    }
}

impl<I> SingleCalc<I> for HamiltonianTermsCalc {
    type Input = HamiltonianTermsInput;
    type Data = TermsData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut HamiltonianTermsInput,
    ) -> impl IntoIterator<Item = Result<TermsData>> {
        let terms: Vec<(Box<str>, OperatorData)> = if let Some(distance) = &input.distance {
            let r = atomic_units::units_converter().scalar_value(distance);

            (system.radial_terms().iter())
                .map(|term| {
                    let data = OperatorData {
                        matrix: mat_as_nested_vec((*term.masking).as_ref()),
                        coupling: term.curve.value(r),
                    };

                    (term.name.clone(), data)
                })
                .collect()
        } else {
            (system.asymptotic_terms().iter())
                .map(|term| {
                    let data = OperatorData {
                        matrix: mat_as_nested_vec(term.blocks.as_matrix().as_ref()),
                        coupling: term.factor,
                    };

                    (term.name.clone(), data)
                })
                .collect()
        };

        let Some(name) = &input.term_name else {
            return [Ok(TermsData(terms))];
        };

        let names: Vec<&Box<str>> = terms.iter().map(|(term, _)| term).collect();
        let kind = if input.distance.is_some() { "radial" } else { "asymptotic" };
        let message = format!("no {kind} term {name}, available {names:?}");

        match terms.into_iter().find(|(term, _)| term == name) {
            Some(term) => [Ok(TermsData(vec![term]))],
            None => [Err(anyhow::anyhow!(message))],
        }
    }
}

/// Modifiers of the Hamiltonian terms input: `distance`.
pub fn hamiltonian_terms_mods<I: 'static>() -> ModifierRegistry<I, HamiltonianTermsInput> {
    ModifierRegistry::new().with(
        "distance",
        ModifierRecipe::set_calc(|c: &mut HamiltonianTermsInput, d: &Scalar<Length>| c.distance = Some(d.clone())),
    )
}

/// The S matrix of a collision, propagated outwards from `r_min`, where all channels must be
/// locally closed.
pub struct ScatteringCalc;

impl<I> SingleCalc<I> for ScatteringCalc {
    type Input = ScatteringCalcInput;
    type Data = SMatrixData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ScatteringCalcInput,
    ) -> impl IntoIterator<Item = Result<SMatrixData>> {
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

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use cc_math_utils::assert_approx_eq;
    use hilbert_space::factor_diag_mel;
    use hilbert_space::faer::{
        Mat,
        Side,
    };
    use serde_json::json;

    use super::*;
    use crate::calculations::dependence::ModifierLookup;
    use crate::graph::toy::{
        Params,
        Toy,
        flip,
        rotation,
        toy,
        well,
    };

    fn default_toy() -> Toy {
        toy(Params::default(), Arc::new(AtomicUsize::new(0)))
    }

    fn single<D>(results: impl IntoIterator<Item = Result<D>>) -> Result<D> {
        let mut results = results.into_iter();
        let result = results.next().expect("one result");
        assert!(results.next().is_none(), "more than one result");

        result
    }

    /// The lowest asymptotic level of the default toy system (block `l = 0`): `B - √2 mixing`.
    const THRESHOLD: f64 = 2.0 - 0.25 * SQRT_2;

    /// Returns `H + V + L² / 2μr²` of the default toy system at `r`, assembled directly.
    fn effective_hamiltonian(toy: &mut Toy, r: f64) -> Mat<f64> {
        let params = Params::default();
        let basis = toy.system.get(toy.basis);
        let centrifugal = factor_diag_mel!([toy.l], |[l]| (l * (l + 1)) as f64).assemble(&basis);

        params.b_field * rotation(toy.l).assemble(&basis)
            + params.mixing * flip(toy.m).assemble(&basis)
            + params.depth * well(toy.m).assemble(&basis)
            + (1.0 / (2.0 * params.red_mass * r * r)) * centrifugal
    }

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

    #[test]
    fn test_collision_w_matrix() {
        let mut toy = default_toy();
        let (r, energy, red_mass) = (1.5, 0.1, Params::default().red_mass);

        let w_matrix = collision_w_matrix(&mut toy.system, energy, 0);
        let mut w = w_matrix.id().clone();
        w_matrix.value_inplace(r, &mut w);

        // W = 2μ (E - H - V - L² / 2μr²), with E above the lowest threshold
        let n = w.nrows();
        let expected =
            (2.0 * red_mass) * ((THRESHOLD + energy) * Mat::<f64>::identity(n, n) - effective_hamiltonian(&mut toy, r));
        assert!((&w - &expected).norm_max() < 1e-12, "{w:?} != {expected:?}");
    }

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
        assert_approx_eq!(iter => adiabats.0, expected, 1e-12);

        input.entrance = Some(0);
        let adiabats = single(AdiabatsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        let shifted: Vec<f64> = expected.iter().map(|e| e - THRESHOLD).collect();
        assert_approx_eq!(iter => adiabats.0, shifted, 1e-12);
    }

    #[test]
    fn test_hamiltonian_terms() {
        let mut toy = default_toy();
        let basis = toy.system.get(toy.basis);
        let names = |terms: &TermsData| terms.0.iter().map(|(name, _)| name.to_string()).collect::<Vec<_>>();
        let mut input = HamiltonianTermsInput::default();

        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["rotation", "mixing"]);
        assert_eq!(terms.0[0].1.coupling, 2.0);
        assert_eq!(
            terms.0[0].1.matrix,
            mat_as_nested_vec(rotation(toy.l).assemble(&basis).as_ref())
        );
        assert_eq!(terms.0[1].1.coupling, 0.25);

        // the JSON object keeps the order of the terms
        let json = serde_json::to_string(&terms).unwrap();
        assert!(json.find("rotation").unwrap() < json.find("mixing").unwrap());

        input.distance = Some(Scalar::new(1.5, Length, "bohr"));
        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["well"]);
        assert_eq!(terms.0[0].1.coupling, -3.0);
        assert_eq!(terms.0[0].1.matrix, mat_as_nested_vec(well(toy.m).assemble(&basis).as_ref()));

        input.term_name = Some("rotation".into());
        let error = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap_err();
        assert_eq!(error.to_string(), r#"no radial term rotation, available ["well"]"#);

        input.distance = None;
        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["rotation"]);
    }

    #[test]
    fn test_distance_mods() {
        let mut toy = default_toy();
        let distance = json!([2.0, "bohr"]);

        let mut input = AdiabatsInput::default();
        let modifier = adiabats_mods().create("distance", distance.clone()).unwrap();
        modifier.apply(&mut toy.system.inputs_mut(), &mut input);
        assert_eq!(input.distance, Scalar::new(2.0, Length, "bohr"));

        let mut input = HamiltonianTermsInput::default();
        let modifier = hamiltonian_terms_mods().create("distance", distance).unwrap();
        modifier.apply(&mut toy.system.inputs_mut(), &mut input);
        assert_eq!(input.distance, Some(Scalar::new(2.0, Length, "bohr")));
    }
}
