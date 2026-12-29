//! `single channel`: one channel of orbital angular momentum `l` with the potential curve `pec`.
//!
//! The system has the single state `|l⟩` and the radial term `pec` (masking `[[1]]`), so the
//! calculations are those of [`single_channel`].
//!
//! [`single_channel`]: coupled_chan_rs::cc_calculations::calculations::single_channel

use std::collections::BTreeMap;
use std::sync::Arc;

use coupled_chan_rs::atomic_systems::interactions::Interactions;
use coupled_chan_rs::atomic_systems::interactions::pec::{
    PecScaling,
    PecScalingChange,
};
use coupled_chan_rs::cc_calculations::calculations::single_channel::{
    PotentialValuesCalc,
    SingleChanBoundInput,
    SingleChanBoundStatesCalc,
    SingleChanScatteringCalc,
    potential_mods,
    single_chan_bound_states_mods,
    single_chan_bound_states_search_mods,
    single_chan_scattering_mods,
};
use coupled_chan_rs::cc_calculations::{
    Calculations,
    DependenceCalc,
};
use coupled_chan_rs::cc_system::{
    Channels,
    ScalarSource,
    SystemBuilder,
};
use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
use coupled_chan_rs::hilbert_space::factor_space::FactorSpace;
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::unit_systems::quantities::phys_quantities::Mass;
use serde::Deserialize;

/// The basis recipe: the orbital angular momentum of the channel.
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanBasis {
    pub l: u32,
}

/// The parameters of the channel.
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanParams {
    /// reduced mass
    pub mass: Scalar<Mass>,
    pub pec: Interactions,

    #[serde(default)]
    pub pec_scaling: PecScaling,
}

type SingleChanInputs = ProblemInputs<SingleChanProblem>;

/// One channel with a potential curve.
///
/// Basis modifier `l`; parameter modifiers `mass` and `pec_scaling` (changes one scaling type of
/// the curve).
pub struct SingleChanProblem;

impl Problem for SingleChanProblem {
    type BasisRecipe = SingleChanBasis;
    type Params = SingleChanParams;

    const NAME: &str = "single channel";

    const DESCRIPTION: &str = "Single channel problem";

    fn build(mut graph: GraphBuilder, inputs: SingleChanInputs) -> System<SingleChanInputs> {
        let Inputs {
            basis: SingleChanBasisInputs { l },
            params: SingleChanParamsInputs { mass, pec, pec_scaling },
        } = inputs;

        let channels = derived!(graph, |l| {
            let mut space = FactorSpace::new();
            let l_factor = space.push_factor(vec![*l]);

            Channels::of_basis(&Arc::new(space).select(|_| true, |x| x[l_factor]), |&l| l)
        });
        let red_mass = mass.au_node(&mut graph);
        let masking = graph.derived_no_eq(|_| Matrix::identity(1, 1));
        let curve = derived!(graph, no_eq, |pec, pec_scaling| pec.scaled_interactions(*pec_scaling));

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        builder.radial_term("pec", masking, curve);

        builder.build()
    }

    fn basis_mods<C: 'static>() -> ModifierRegistry<SingleChanInputs, C> {
        ModifierRegistry::new().with("l", ModifierRecipe::set_input(|i: &SingleChanInputs| i.basis.l))
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<SingleChanInputs, C> {
        ModifierRegistry::new()
            .with("mass", ModifierRecipe::set_input(|i: &SingleChanInputs| i.params.mass))
            .with(
                "pec_scaling",
                ModifierRecipe::update_input(
                    |i: &SingleChanInputs| i.params.pec_scaling,
                    |scaling: &mut PecScaling, change: &PecScalingChange| {
                        scaling.modify(change.scaling, change.scaling_type)
                    },
                ),
            )
    }

    /// Returns the calculations:
    ///
    /// - `pec scan`: the effective potential, with the modifiers of its calculation only;
    /// - `scattering scan`, `bound states scan`: over the basis, the parameters and their
    ///   calculation inputs.
    ///
    /// Bound states search over the parameters and the energy.
    fn calculations() -> Calculations<Self> {
        let bound_states =
            SingleChanBoundStatesCalc::new(Self::params_mods().extend(single_chan_bound_states_search_mods()));

        BTreeMap::from([
            (
                "pec scan".into(),
                Box::new(DependenceCalc::new(PotentialValuesCalc, potential_mods())) as _,
            ),
            (
                "scattering scan".into(),
                Box::new(DependenceCalc::new(
                    SingleChanScatteringCalc,
                    Self::basis_mods()
                        .extend(Self::params_mods())
                        .extend(single_chan_scattering_mods()),
                )) as _,
            ),
            (
                "bound states scan".into(),
                Box::new(DependenceCalc::new(
                    bound_states,
                    Self::basis_mods::<SingleChanBoundInput>()
                        .extend(Self::params_mods())
                        .extend(single_chan_bound_states_mods()),
                )) as _,
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use coupled_chan_rs::atomic_systems::interactions::pec::PecScalingType;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::cc_system::au;
    use coupled_chan_rs::coupled_chan::Interaction;
    use serde_json::json;

    use super::*;

    fn inputs() -> (SingleChanBasis, SingleChanParams) {
        let basis = json!({ "l": 2 });
        let params = json!({
            "mass": [10.0, "u"],
            "pec": { "lenard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
            "pec_scaling": { "full": 0.5 }
        });

        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    /// The system has one channel of `l` with the scaled curve; the modifiers change `l` and the
    /// scaling.
    #[test]
    fn test_system() {
        let (basis, params) = inputs();
        let curve = |scaling| params.pec.scaled_interactions(scaling);
        let expected = curve(PecScaling::new(0.5, PecScalingType::Full));
        let mut system = SingleChanProblem::system(basis, params.clone());

        assert_eq!(system.channels().l(), [2]);
        assert_eq!(system.red_mass(), au(&params.mass));
        let terms = system.radial_terms();
        assert_eq!(terms.len(), 1);
        assert_eq!(&*terms[0].name, "pec");
        assert_eq!(*terms[0].masking, Matrix::identity(1, 1));
        for r in [5.0, 7.0, 20.0] {
            assert_eq!(terms[0].curve.value(r), expected.value(r));
        }

        let modifiers = SingleChanProblem::basis_mods::<()>().extend(SingleChanProblem::params_mods());
        for (name, value) in [("l", json!(0)), ("pec_scaling", json!({ "scaling": 0.8 }))] {
            modifiers
                .create(name, value)
                .unwrap()
                .apply(&mut system.inputs_mut(), &mut ());
        }
        assert_eq!(system.channels().l(), [0]);
        let expected = curve(PecScaling::new(0.8, PecScalingType::Full));
        for r in [5.0, 7.0, 20.0] {
            assert_eq!(system.radial_terms()[0].curve.value(r), expected.value(r));
        }
    }
}
