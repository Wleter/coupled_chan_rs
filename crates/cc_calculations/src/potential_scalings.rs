//! Modifiers of the scalings of interaction curves.

use anyhow::Result;
use atomic_systems::interactions::SpinConfiguration;
use atomic_systems::interactions::pec::{
    PecPolarizationScaling,
    PecPolarizationScalings,
    PecPolarizations,
    PecScalingChange,
    PecScalingType,
};
use atomic_systems::interactions::pes::{
    LegendreComponents,
    PesPolarizationScaling,
    PesPolarizationScalings,
    PesPolarizations,
};
use cc_system::Input;
use serde_json::Number;

use crate::modifier::{
    GridValue,
    ModifierRecipe,
};

/// Returns the given parts separated by commas, `None` if there are none.
fn join_parts<const N: usize>(parts: [Option<String>; N]) -> Option<String> {
    let parts: Vec<String> = parts.into_iter().flatten().collect();

    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Returns the name of `configuration`, the same for equal ones, e.g. `singlet` also for the spin
/// 0.
fn configuration_name(configuration: SpinConfiguration) -> String {
    let configurations = SpinConfiguration::get_configurations(configuration.as_spin());

    configurations.last().expect("spin 0 is always included").to_string()
}

/// Returns the name of `scaling_type`, `None` for the full scaling.
fn scaling_type_name(scaling_type: PecScalingType) -> Option<String> {
    match scaling_type {
        PecScalingType::Full => None,
        PecScalingType::ShortRange => Some("short_range".into()),
        PecScalingType::LongRange => Some("long_range".into()),
    }
}

/// The number is the scaling value; setting it keeps the type.
impl GridValue for PecScalingChange {
    /// The type, unless it is the full scaling.
    fn part(&self) -> Option<String> {
        scaling_type_name(self.scaling_type)
    }

    fn to_number(&self) -> Result<Number> {
        self.scaling.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.scaling.set_number(number)
    }
}

/// The number is the scaling value; setting it keeps the type and configuration.
impl GridValue for PecPolarizationScaling {
    /// The configuration and the type, without those that are absent or the default ones.
    fn part(&self) -> Option<String> {
        join_parts([
            self.configuration.map(configuration_name),
            scaling_type_name(self.scaling_type),
        ])
    }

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
    /// The configuration, the type and the components, without those that are absent or the default
    /// ones.
    fn part(&self) -> Option<String> {
        let components = match self.legendre_components {
            LegendreComponents::All => None,
            LegendreComponents::Isotropic => Some("isotropic".into()),
            LegendreComponents::Anisotropic => Some("anisotropic".into()),
            LegendreComponents::LegendreComponent(lambda) => Some(format!("lambda = {lambda}")),
        };

        join_parts([
            self.configuration.map(configuration_name),
            scaling_type_name(self.scaling_type),
            components,
        ])
    }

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
    use atomic_systems::interactions::Interactions;
    use atomic_systems::interactions::pec::{
        PecScaling,
        ScalingValue,
    };
    use atomic_systems::interactions::pes::{
        PesInteractions,
        PesScaling,
        PesScalings,
    };
    use cc_system::{
        GraphBuilder,
        Parameters,
        System,
    };
    use serde_json::json;

    use super::*;
    use crate::grid::GridParams;
    use crate::modifier::{
        ModifierLookup,
        ModifierRegistry,
    };
    use crate::toy::system_of_inputs;

    #[derive(Parameters)]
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

        system_of_inputs(graph, inputs)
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

    /// Scalings of different parts of the curves are different parameters.
    ///
    /// Regression: a grid of the singlet and the triplet scaling was rejected as two values of
    /// `pec_scaling` at a point.
    #[test]
    fn test_grid_of_parts() {
        let linear = |start: (f64, &str), end: (f64, &str)| {
            let [start, end] = [start, end].map(|(scaling, configuration)| {
                json!({ "pec_scaling": {
                    "scaling": scaling, "configuration": configuration, "scaling_type": "short_range"
                } })
            });
            json!({ "type": "linear", "start": start, "end": end, "n": 3 })
        };
        let cartesian = |components: [serde_json::Value; 2]| -> GridParams {
            serde_json::from_value(json!({ "type": "cartesian", "components": components })).unwrap()
        };
        let singlet = linear((0.5, "singlet"), (1.5, "singlet"));
        let triplet = linear((2.0, "triplet"), (4.0, "triplet"));
        let registry = registry();

        let grid = cartesian([singlet.clone(), triplet]);
        grid.validate_grid(&registry).unwrap();
        let names = grid.names(&registry).unwrap();
        let expected = ["pec_scaling[singlet, short_range]", "pec_scaling[triplet, short_range]"];
        assert_eq!(names.iter().map(ToString::to_string).collect::<Vec<_>>(), expected);

        // the second singlet and the third triplet scaling
        let point = grid.get(5, &registry).unwrap();
        assert_eq!(point.names.to_vec(), names);
        let mut system = system();
        for modifier in &point.modifiers {
            modifier.apply(&mut system.inputs_mut(), &mut ());
        }
        let scalings = system.get(system.inputs().scalings);
        assert_eq!(scaling(&scalings, SpinConfiguration::Singlet).short_range, ScalingValue(1.0));
        assert_eq!(scaling(&scalings, SpinConfiguration::Triplet).short_range, ScalingValue(4.0));

        let repeated = cartesian([singlet.clone(), singlet]).names(&registry).unwrap_err();
        assert_eq!(
            repeated.to_string(),
            "more than one value of pec_scaling[singlet, short_range] at a grid point"
        );

        let mixed: GridParams = serde_json::from_value(linear((0.5, "singlet"), (1.5, "triplet"))).unwrap();
        assert!(mixed.validate_grid(&registry).is_err());
    }

    #[test]
    fn test_parts() {
        let part = |name, value| registry().create(name, value).unwrap().part();

        assert_eq!(part("pec_scaling", json!({"scaling": 0.5})), None);
        for configuration in [json!("singlet"), json!({"spin": 0})] {
            let value = json!({"scaling": 0.5, "configuration": configuration});
            assert_eq!(part("pec_scaling", value).unwrap(), "singlet");
        }
        let value = json!({
            "scaling": 0.5,
            "scaling_type": "long_range",
            "configuration": "doublet",
            "legendre_components": {"LegendreComponent": 2}
        });
        assert_eq!(part("pes_scaling", value).unwrap(), "doublet, long_range, lambda = 2");
        let value = json!({"scaling": 0.5, "legendre_components": "Isotropic"});
        assert_eq!(part("pes_scaling", value).unwrap(), "isotropic");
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
