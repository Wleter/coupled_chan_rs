use std::collections::{
    BTreeSet,
    HashMap,
};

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
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;

use crate::interactions::pec::{
    PecScaling,
    PecScalingType,
};
use crate::interactions::{
    Interactions,
    SpinConfiguration,
    SwitchingRegion,
};

pub struct PesPolarizationSpec<Mask>
where
    Mask: Fn(BasisElementsRef) -> Operator,
{
    pub s_tot: HalfU32,
    pub lambda: u32,
    pub pes: TypedParamId<PesPolarizations>,
    pub scalings: TypedParamId<PesPolarizationScalings>,
    pub masking: Mask,
}

impl<Mask> PotentialSpec for PesPolarizationSpec<Mask>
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
        param_ids![self.pes.vanish(), self.scalings.vanish()]
    }

    fn curve(&self, params: &ParameterRegistry) -> DynInteraction {
        params
            .get(self.pes)
            .scaled_component(self.s_tot, self.lambda, params.get(self.scalings))
            .unwrap_or_else(|| panic!("input does not have PES for S_tot = {}", self.s_tot))
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
pub enum PesInteractions {
    LegendreComponents(HashMap<u32, Interactions>),
    Transition {
        near: Box<PesInteractions>,
        far: Box<PesInteractions>,
        r_start_switch: Scalar<Length>,
        r_end_switch: Scalar<Length>,
        switching: SwitchingRegion,
    },
}

impl PesInteractions {
    /// Returns the Legendre components `λ` of the surface, ascending.
    pub fn components(&self) -> Vec<u32> {
        self.component_set().into_iter().collect()
    }

    fn component_set(&self) -> BTreeSet<u32> {
        match self {
            PesInteractions::LegendreComponents(hash_map) => hash_map.keys().copied().collect(),
            PesInteractions::Transition { near, far, .. } => {
                let mut components = near.component_set();
                components.extend(far.component_set());

                components
            }
        }
    }

    pub fn legendre_component(&self, lambda: u32) -> Interactions {
        match self {
            PesInteractions::LegendreComponents(hash_map) => hash_map.get(&lambda).unwrap_or(&Interactions::Null).clone(),
            PesInteractions::Transition {
                near,
                far,
                r_start_switch,
                r_end_switch,
                switching,
            } => {
                let near = near.legendre_component(lambda);
                let far = far.legendre_component(lambda);

                Interactions::Transition {
                    near: Box::new(near),
                    far: Box::new(far),
                    r_start_switch: r_start_switch.clone(),
                    r_end_switch: r_end_switch.clone(),
                    switching: *switching,
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum LegendreComponents {
    #[default]
    All,
    Isotropic,
    Anisotropic,
    LegendreComponent(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct PesScaling {
    pub scaling: PecScaling,
    pub legendre_components: LegendreComponents,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PesScalings(pub Vec<PesScaling>);

impl PesScalings {
    pub fn legendre_component(&self, lambda: u32) -> PecScaling {
        let mut scaling = PecScaling::default();

        for s in &self.0 {
            if matches!(s.legendre_components, LegendreComponents::All)
                || matches!(s.legendre_components, LegendreComponents::LegendreComponent(x) if x == lambda)
                || (lambda == 0 && matches!(s.legendre_components, LegendreComponents::Isotropic))
                || (lambda != 0 && matches!(s.legendre_components, LegendreComponents::Anisotropic))
            {
                scaling.prod_mut(s.scaling);
            }
        }

        scaling
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PesPolarizations(pub HashMap<SpinConfiguration, PesInteractions>);

impl PesPolarizations {
    /// Returns the Legendre components of the surface of total spin `s_tot`, ascending, or `None`
    /// if there is no surface of `s_tot`.
    pub fn components(&self, s_tot: HalfU32) -> Option<Vec<u32>> {
        self.0.get(&SpinConfiguration::Spin(s_tot)).map(PesInteractions::components)
    }

    /// Returns the Legendre component `lambda` of the surface of total spin `s_tot`, scaled by its
    /// scalings in `scalings` (none if it has none), or `None` if there is no surface of `s_tot`.
    /// A component the surface does not have is the null curve.
    pub fn scaled_component(
        &self,
        s_tot: HalfU32,
        lambda: u32,
        scalings: &PesPolarizationScalings,
    ) -> Option<DynInteraction> {
        let configuration = SpinConfiguration::Spin(s_tot);
        let interaction = self.0.get(&configuration)?.legendre_component(lambda);
        let scaling = scalings
            .0
            .get(&configuration)
            .map(|s| s.legendre_component(lambda))
            .unwrap_or_default();

        Some(interaction.scaled_interactions(scaling))
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Default, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PesPolarizationScalings(pub HashMap<SpinConfiguration, PesScalings>);

impl PesPolarizationScalings {
    /// Sets the scaling of the Legendre components of `scaling`, for its configuration if it has
    /// one and for every configuration of `pes` otherwise: it replaces a scaling of the same
    /// components, or is added to the others.
    pub fn apply(&mut self, scaling: &PesPolarizationScaling, pes: &PesPolarizations) {
        let configurations: Vec<SpinConfiguration> = match scaling.configuration {
            Some(configuration) => vec![configuration],
            None => pes.0.keys().copied().collect(),
        };

        for configuration in configurations {
            let scalings = &mut self.0.entry(configuration).or_default().0;
            let new = scaling.into_pes_scaling();

            match scalings
                .iter_mut()
                .find(|s| s.legendre_components == scaling.legendre_components)
            {
                Some(s) => *s = new,
                None => scalings.push(new),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct PesPolarizationScaling {
    pub scaling: f64,
    #[serde(default)]
    pub scaling_type: PecScalingType,
    #[serde(default)]
    pub configuration: Option<SpinConfiguration>,
    #[serde(default)]
    pub legendre_components: LegendreComponents,
}

impl PesPolarizationScaling {
    pub fn into_pes_scaling(self) -> PesScaling {
        PesScaling {
            scaling: PecScaling::new(self.scaling, self.scaling_type),
            legendre_components: self.legendre_components,
        }
    }
}
