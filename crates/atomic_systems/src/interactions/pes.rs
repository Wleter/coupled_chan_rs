use std::collections::{
    BTreeSet,
    HashMap,
};

use coupled_chan::DynInteraction;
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

/// A potential surface of a rotor and an atom, as a sum of curves times Legendre polynomials
/// `P_λ(cos θ)`.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
pub enum PesInteractions {
    /// the curves by `λ`, e.g. `{ "0": .., "2": .. }`
    LegendreComponents(HashMap<u32, Interactions>),
    /// one surface at short range and another at long range, with a smooth transition between them
    Transition {
        /// surface at distances below `r_start_switch`
        near: Box<PesInteractions>,
        /// surface at distances above `r_end_switch`
        far: Box<PesInteractions>,
        /// distance where the transition starts
        r_start_switch: Scalar<Length>,
        /// distance where the transition ends
        r_end_switch: Scalar<Length>,
        /// function that gives the weight of `far` in the transition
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

/// The Legendre components of a surface that are scaled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum LegendreComponents {
    /// all components
    #[default]
    All,
    /// the component `λ = 0`
    Isotropic,
    /// the components `λ > 0`
    Anisotropic,
    /// the component of the given `λ`
    LegendreComponent(u32),
}

/// A scaling of a part of a potential surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct PesScaling {
    /// scaling factors of the curves
    pub scaling: PecScaling,
    /// components that are scaled, by default all
    pub legendre_components: LegendreComponents,
}

/// Scalings of a potential surface; the factors of a component that several of them scale are
/// multiplied.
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

/// The potential surfaces of the total electronic spins, under the keys `singlet`, `doublet`,
/// `triplet`, up to `decet`.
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

/// The scalings of the potential surfaces of the total electronic spins, under the keys `singlet`,
/// `doublet`, `triplet`, up to `decet`; surfaces without one are not scaled.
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
#[serde(deny_unknown_fields)]
pub struct PesPolarizationScaling {
    /// scaling factor
    pub scaling: f64,
    /// part of the curves that is scaled, by default the whole curves
    #[serde(default)]
    pub scaling_type: PecScalingType,
    /// total electronic spin of the scaled surface, all surfaces if absent
    #[serde(default)]
    pub configuration: Option<SpinConfiguration>,
    /// components that are scaled, by default all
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
