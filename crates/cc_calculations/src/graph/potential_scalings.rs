//! Modifiers of the scalings of interaction curves.

use anyhow::Result;
use atomic_systems::interactions::pec::{
    PecPolarizationScaling,
    PecPolarizationScalings,
    PecPolarizations,
    PecScalingChange,
};
use atomic_systems::interactions::pes::{
    PesPolarizationScaling,
    PesPolarizationScalings,
    PesPolarizations,
};
use cc_system::graph::Input;
use serde_json::Number;

use crate::graph::{
    GridValue,
    ModifierRecipe,
};

/// The number is the scaling value; setting it keeps the type.
impl GridValue for PecScalingChange {
    fn to_number(&self) -> Result<Number> {
        self.scaling.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.scaling.set_number(number)
    }
}

/// The number is the scaling value; setting it keeps the type and configuration.
impl GridValue for PecPolarizationScaling {
    fn to_number(&self) -> Result<Number> {
        self.scaling.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.scaling.set_number(number)
    }
}

/// Creates a recipe of modifiers that apply their [`PecPolarizationScaling`] to the scalings of the
/// curves `(curves, scalings)` selected by `select` (see [`PecPolarizationScalings::apply`]).
pub fn pec_scaling_recipe<I: 'static, C: 'static>(
    select: impl Fn(&I) -> (Input<PecPolarizations>, Input<PecPolarizationScalings>) + Send + Sync + 'static,
) -> ModifierRecipe<I, C> {
    ModifierRecipe::new(move |scaling: &PecPolarizationScaling, inputs, _| {
        let (curves, scalings) = select(inputs.handles());
        let curves = inputs.get(curves);
        inputs.update(scalings, |scalings| scalings.apply(scaling, &curves));
    })
}

/// The number is the scaling value; setting it keeps the type, configuration and components.
impl GridValue for PesPolarizationScaling {
    fn to_number(&self) -> Result<Number> {
        self.scaling.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.scaling.set_number(number)
    }
}

/// Creates a recipe of modifiers that apply their [`PesPolarizationScaling`] to the scalings of the
/// surfaces `(surfaces, scalings)` selected by `select` (see [`PesPolarizationScalings::apply`]).
pub fn pes_scaling_recipe<I: 'static, C: 'static>(
    select: impl Fn(&I) -> (Input<PesPolarizations>, Input<PesPolarizationScalings>) + Send + Sync + 'static,
) -> ModifierRecipe<I, C> {
    ModifierRecipe::new(move |scaling: &PesPolarizationScaling, inputs, _| {
        let (surfaces, scalings) = select(inputs.handles());
        let surfaces = inputs.get(surfaces);
        inputs.update(scalings, |scalings| scalings.apply(scaling, &surfaces));
    })
}

#[cfg(test)]
mod tests {
    use atomic_systems::interactions::pec::{
        PecScaling,
        PecScalingType,
        ScalingValue,
    };
    use atomic_systems::interactions::pes::{
        LegendreComponents,
        PesInteractions,
        PesScaling,
        PesScalings,
    };
    use atomic_systems::interactions::{
        Interactions,
        SpinConfiguration,
    };
    use std::sync::Arc;

    use cc_system::graph::{
        Channels,
        GraphBuilder,
        GraphParameters,
        System,
        SystemBuilder,
    };
    use hilbert_space::factor_space::FactorSpace;
    use serde_json::json;

    use super::*;
    use crate::calculations::dependence::ModifierLookup;
    use crate::graph::ModifierRegistry;

    #[derive(GraphParameters)]
    struct Params {
        curves: PecPolarizations,
        scalings: PecPolarizationScalings,
        surfaces: PesPolarizations,
        surface_scalings: PesPolarizationScalings,
    }

    fn system() -> System<ParamsInputs> {
        let singlet = SpinConfiguration::Singlet;
        let triplet = SpinConfiguration::Triplet;
        let surface = || PesInteractions::LegendreComponents([(0, Interactions::Null)].into());
        let isotropic = PesScaling {
            scaling: PecScaling::new(3.0, PecScalingType::Full),
            legendre_components: LegendreComponents::Isotropic,
        };
        let params = Params {
            curves: PecPolarizations([(singlet, Interactions::Null), (triplet, Interactions::Null)].into()),
            scalings: PecPolarizationScalings([(triplet, PecScaling::new(2.0, PecScalingType::LongRange))].into()),
            surfaces: PesPolarizations([(singlet, surface()), (triplet, surface())].into()),
            surface_scalings: PesPolarizationScalings([(triplet, PesScalings(vec![isotropic]))].into()),
        };

        let mut graph = GraphBuilder::new();
        let inputs = params.add_inputs(&mut graph);
        // one channel and no terms: the test only changes inputs
        let channels = graph.derived(|_| {
            let mut space = FactorSpace::new();
            let l = space.push_factor(vec![0_u32]);

            Channels::of_basis(&Arc::new(space).select(|_| true, |x| x[l]), |&l| l)
        });
        let red_mass = graph.derived(|_| 1.0);

        SystemBuilder::new(graph, inputs, channels, red_mass).build()
    }

    fn registry() -> ModifierRegistry<ParamsInputs, ()> {
        ModifierRegistry::new()
            .with("pec_scaling", pec_scaling_recipe(|i: &ParamsInputs| (i.curves, i.scalings)))
            .with(
                "pes_scaling",
                pes_scaling_recipe(|i: &ParamsInputs| (i.surfaces, i.surface_scalings)),
            )
    }

    fn scaling(scalings: &PecPolarizationScalings, configuration: SpinConfiguration) -> PecScaling {
        scalings.0[&configuration]
    }

    #[test]
    fn test_all_configurations() {
        let mut system = system();
        let modifier = registry()
            .create("pec_scaling", json!({"scaling": 0.5, "scaling_type": "short_range"}))
            .unwrap();
        modifier.apply(&mut system.inputs_mut(), &mut ());

        let scalings = system.get(system.inputs().scalings);
        assert_eq!(
            scaling(&scalings, SpinConfiguration::Singlet),
            PecScaling::new(0.5, PecScalingType::ShortRange)
        );
        let triplet = scaling(&scalings, SpinConfiguration::Triplet);
        assert_eq!(triplet.short_range, ScalingValue(0.5));
        assert_eq!(triplet.long_range, ScalingValue(2.0));
    }

    #[test]
    fn test_one_configuration() {
        let mut system = system();
        let mut modifier = registry()
            .create("pec_scaling", json!({"scaling": 0.5, "configuration": "singlet"}))
            .unwrap();
        modifier.set_number(Number::from_f64(0.25).unwrap()).unwrap();
        assert_eq!(modifier.as_number().unwrap(), Number::from_f64(0.25).unwrap());
        modifier.apply(&mut system.inputs_mut(), &mut ());

        let scalings = system.get(system.inputs().scalings);
        assert_eq!(
            scaling(&scalings, SpinConfiguration::Singlet),
            PecScaling::new(0.25, PecScalingType::Full)
        );
        assert_eq!(
            scaling(&scalings, SpinConfiguration::Triplet),
            PecScaling::new(2.0, PecScalingType::LongRange)
        );
    }

    /// A scaling of other components is added; one of the same components replaces it.
    #[test]
    fn test_surface_scalings() {
        let mut system = system();
        let registry = registry();
        for value in [
            json!({"scaling": 0.5, "legendre_components": "Anisotropic"}),
            json!({"scaling": 0.25, "configuration": "triplet", "legendre_components": "Isotropic"}),
        ] {
            let modifier = registry.create("pes_scaling", value).unwrap();
            modifier.apply(&mut system.inputs_mut(), &mut ());
        }

        let scalings = system.get(system.inputs().surface_scalings);
        let component = |configuration, lambda| scalings.0[&configuration].legendre_component(lambda);
        assert_eq!(component(SpinConfiguration::Singlet, 0), PecScaling::default());
        assert_eq!(
            component(SpinConfiguration::Singlet, 2),
            PecScaling::new(0.5, PecScalingType::Full)
        );
        assert_eq!(
            component(SpinConfiguration::Triplet, 0),
            PecScaling::new(0.25, PecScalingType::Full)
        );
        assert_eq!(
            component(SpinConfiguration::Triplet, 2),
            PecScaling::new(0.5, PecScalingType::Full)
        );
    }
}
