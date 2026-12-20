use std::collections::HashMap;
use std::marker::PhantomData;

use atomic_systems::interactions::pec::PecScalingType;
use cc_calculations::calculations::bound_states::{
    BoundSearchSettings,
    RegionParams,
    WaveFunctionData,
    bound_region,
    dependant_search,
    locate_states,
    modify_from_f64,
};
use cc_calculations::calculations::dependence::DependenceCalc;
use cc_calculations::calculations::levels::EnergyLevelsData;
use cc_calculations::calculations::modifications::{
    FloatCalcMod,
    ModificationAction,
    ModifyParam,
    ModifyRegistry,
    NumberCalcMod,
    ScalarCalcMod,
    ScalarParamMod,
};
use cc_calculations::calculations::{
    Modified,
    SingleCalc,
};
use cc_calculations::{
    InputData,
    modify_recipe,
};
use cc_system::hamiltonian_spec::HamiltonianSpec;
use cc_system::orbital_basis::{
    OrbitalBasis,
    OrbitalBasisElements,
    OrbitalRecipe,
};
use cc_system::param_ids;
use cc_system::param_modifications::ParamModifications;
use cc_system::parameters::{
    Parameters,
    TypedParamId,
};
use coupled_chan::cc_propagator::{
    Boundary,
    Direction,
};
use coupled_chan::single_chan::airy::AiryMethod;
use coupled_chan::single_chan::bound::BoundSetup;
use coupled_chan::single_chan::log_derivative::LogDerivativeMethod;
use coupled_chan::single_chan::s_matrix::SValue;
use coupled_chan::single_chan::{
    SingleChanLogDerivMethod,
    SingleChanLogDerivPropagator,
    WFunction,
};
use coupled_chan::{
    CollisionWFunction,
    DynInteraction,
};
use hilbert_space::faer::complex::Complex64;
use hilbert_space::space::SpaceBasis;
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::Number;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
    Mass,
};

use crate::problems::Problem;
use atomic_systems::interactions::Interactions;
use atomic_systems::interactions::pec::PecScaling;
use cc_calculations::calculations::DynCalc;
use cc_calculations::calculations::scattering::{
    self,
    ConstRefStep,
    LinearRefStep,
};

#[derive(Default)]
pub struct SingleChanProblem {
    pub calculations: HashMap<Box<str>, Box<dyn DynCalc<Self>>>,
}

impl SingleChanProblem {
    pub fn new() -> Self {
        let mut calculations: HashMap<Box<str>, Box<dyn DynCalc<Self>>> = HashMap::default();
        calculations.extend([
            ("pec scan".into(), pec_values_calc()),
            ("scattering scan".into(), single_chan_scattering_problem()),
            ("bound states scan".into(), single_chan_bound_states_problem()),
        ]);

        Self { calculations }
    }
}

impl Problem for SingleChanProblem {
    type BasisRecipe = SingleChanBasis;
    type Params = SingleChanParams;

    const NAME: &str = "single channel";

    const DESCRIPTION: &str = "Single channel problem";

    fn build(basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> HamiltonianSpec {
        let mut basis = SpaceBasis::default();

        let l = OrbitalRecipe::Single(basis_recipe.l);
        let l = OrbitalBasis::new(l, &mut basis);

        let elements = basis.get_basis();
        let elements = OrbitalBasisElements::from_orbital(elements, &l);

        HamiltonianSpec::new(elements)
    }

    fn calculations(&self) -> &HashMap<Box<str>, Box<dyn DynCalc<Self>>> {
        &self.calculations
    }
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanBasis {
    l: u32,
}

#[derive(Debug, Clone, Deserialize, cc_system::Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanParams {
    mass: Scalar<Mass>,
    pec: Interactions,

    #[serde(default)]
    pec_scaling: PecScaling,
}

fn params_calc_mods<C: InputData + 'static>() -> ModifyRegistry<SingleChanProblem, C> {
    let ids = SingleChanParams::ids();

    ModifyRegistry::from([
        ("mass", modify_recipe!(|m| ScalarParamMod::new(m, ids.mass))),
        (
            "l",
            modify_recipe!(|l| NumberCalcMod::new(l, |r: &mut SingleChanBasis, v| r.l = v)),
        ),
        ("pec_scaling", modify_recipe!(|s| ScalingMod::new(s, ids.pec_scaling))),
    ])
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
struct ScatteringCalcInput {
    energy: Scalar<Energy>,

    r_min: Scalar<Length>,
    r_max: Scalar<Length>,
    #[serde(default)]
    boundary: scattering::Boundary,

    propagator: SingleChanPropagator,
}

fn pec_values_calc() -> Box<dyn DynCalc<SingleChanProblem>> {
    let scattering = PecValues;
    let registry = ModifyRegistry::from([(
        "distance",
        modify_recipe!(|d| ScalarCalcMod::new(d, |r: &mut PecValuesInput, v| r.distance = v)),
    )]);

    Box::new(DependenceCalc::new(scattering, registry))
}

#[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
struct PecValuesInput {
    distance: Scalar<Length>,
}

struct PecValues;

impl SingleCalc for PecValues {
    type P = SingleChanProblem;
    type CalcInput = PecValuesInput;
    type Data = EnergyLevelsData;

    fn calculate(
        &self,
        modified: &mut Modified<Self::P, PecValuesInput>,
        _problem: &Self::P,
    ) -> impl IntoIterator<Item = anyhow::Result<Self::Data>> {
        let converter = atomic_units::units_converter();
        let ids = SingleChanParams::ids();
        let registry = modified.system.param_registry();

        let mass = converter.scalar_value(registry.get(ids.mass));
        let w_function = CollisionWFunction::new(
            registry.get(ids.pec).scaled_interactions(*registry.get(ids.pec_scaling)),
            mass,
            0.,
            modified.basis.l,
        );
        let value = w_function.value(converter.scalar_value(&modified.calc_input.distance));

        [Ok(EnergyLevelsData(vec![value / (-2. * mass)]))]
    }
}

fn single_chan_scattering_problem() -> Box<dyn DynCalc<SingleChanProblem>> {
    let scattering = SingleChanScattering;
    let registry = params_calc_mods().extend(ModifyRegistry::from([
        (
            "energy",
            modify_recipe!(|e| ScalarCalcMod::new(e, |r: &mut ScatteringCalcInput, v| r.energy = v)),
        ),
        (
            "r_min",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut ScatteringCalcInput, v| r.r_min = v)),
        ),
        (
            "r_max",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut ScatteringCalcInput, v| r.r_max = v)),
        ),
        (
            "step_scaling",
            modify_recipe!(|x| FloatCalcMod::new(x, |r: &mut ScatteringCalcInput, v| r.propagator.scale_step(v))),
        ),
    ]));

    Box::new(DependenceCalc::new(scattering, registry))
}

struct SingleChanScattering;

impl SingleCalc for SingleChanScattering {
    type P = SingleChanProblem;
    type CalcInput = ScatteringCalcInput;
    type Data = SValueData;

    fn calculate(
        &self,
        modified: &mut Modified<Self::P, ScatteringCalcInput>,
        _problem: &Self::P,
    ) -> impl IntoIterator<Item = anyhow::Result<SValueData>> {
        let converter = atomic_units::units_converter();
        let ids = SingleChanParams::ids();
        let registry = modified.system.param_registry();

        let w_function = CollisionWFunction::new(
            registry.get(ids.pec).scaled_interactions(*registry.get(ids.pec_scaling)),
            converter.scalar_value(registry.get(ids.mass)),
            converter.scalar_value(&modified.calc_input.energy),
            modified.basis.l,
        );

        let r_min = converter.scalar_value(&modified.calc_input.r_min);
        let boundary =
            modified
                .calc_input
                .boundary
                .condition()
                .single_channel_boundary(r_min, Direction::Outwards, &w_function);
        let r_max = converter.scalar_value(&modified.calc_input.r_max);

        let mut prop = modified.calc_input.propagator.propagator(boundary, &w_function);
        let s_value = SValue::from_log_deriv(prop.propagate_to(r_max), &w_function);

        let s_value = SValueData {
            s_value: s_value.value,
            momentum: s_value.momentum,
            s_length: s_value.scattering_length().re,
            cross_section: s_value.elastic_cross_sect(),
        };

        [Ok(s_value)]
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct SValueData {
    s_value: Complex64,
    momentum: f64,
    s_length: f64,
    cross_section: f64,
}

fn single_chan_bound_states_problem() -> Box<dyn DynCalc<SingleChanProblem>> {
    let ids = SingleChanParams::ids();
    let registry = params_calc_mods().extend(ModifyRegistry::from([
        (
            "energy",
            modify_recipe!(|e| ScalarCalcMod::new(e, |r: &mut BoundStateCalcInput, v| r.energy = v)),
        ),
        ("mass", modify_recipe!(|m| ScalarParamMod::new(m, ids.mass))),
        ("pec_scaling", modify_recipe!(|s| ScalingMod::new(s, ids.pec_scaling))),
    ]));

    let bound = BoundStateCalc { registry };
    let registry = params_calc_mods().extend(ModifyRegistry::from([
        (
            "energy",
            modify_recipe!(|e| ScalarCalcMod::new(e, |r: &mut BoundStateCalcInput, v| r.energy = v)),
        ),
        (
            "r_min",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.r_min = v)),
        ),
        (
            "r_max",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.r_max = v)),
        ),
        (
            "step_scaling",
            modify_recipe!(|x| FloatCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.propagator.scale_step(v))),
        ),
    ]));

    Box::new(DependenceCalc::new(bound, registry))
}

/// The input of a single-channel bound-state calculation.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
struct BoundStateCalcInput {
    #[serde(default)]
    energy: Scalar<Energy>,

    dependant: RegionParams,

    #[serde(default)]
    boundaries: (scattering::Boundary, scattering::Boundary),
    r_min: Scalar<Length>,
    r_match: Scalar<Length>,
    r_max: Scalar<Length>,

    /// Coupled channel propagator to use,
    /// inwards propagation can be overridden by
    /// optional `propagator_in` field.
    propagator: SingleChanPropagator,
    #[serde(default)]
    /// Optional overwrite of coupled channel propagator for inwards propagation
    propagator_in: Option<SingleChanPropagator>,

    #[serde(default)]
    get_wave_function: bool,

    #[serde(flatten)]
    search: BoundSearchSettings,
}

impl BoundStateCalcInput {
    /// Returns the matching setup: the region in atomic units, `propagator` outwards and
    /// `propagator_in` (or `propagator`) inwards.
    ///
    /// # Errors
    ///
    /// Returns an error if the radii are not finite and increasing.
    fn setup(&self) -> anyhow::Result<BoundSetup<SingleChanPropagator>> {
        let region = bound_region([&self.r_min, &self.r_match, &self.r_max], &self.boundaries)?;
        let inwards = self.propagator_in.as_ref().unwrap_or(&self.propagator).clone();

        Ok(BoundSetup::new(region, self.propagator.clone(), inwards))
    }
}

struct BoundStateCalc {
    registry: ModifyRegistry<SingleChanProblem, BoundStateCalcInput>,
}

impl SingleCalc for BoundStateCalc {
    type P = SingleChanProblem;
    type CalcInput = BoundStateCalcInput;
    type Data = BoundStateData;

    fn validate_input(&self, calc_input: &Self::CalcInput) -> anyhow::Result<()> {
        let max = &calc_input.dependant.max.name;
        let min = &calc_input.dependant.min.name;
        let err = &calc_input.dependant.err.name;

        if max != min || max != err {
            anyhow::bail!(
                "Bound state dependant have incompatible min, max, err bounds: {} {} {}",
                min,
                max,
                err
            );
        }

        let keys: Vec<&Box<str>> = self.registry.0.keys().collect();
        if keys.iter().find(|&x| *x == max).is_none() {
            anyhow::bail!("Dependant have unknown dependence type - got: {}, available {:?}", max, keys);
        }

        Ok(())
    }

    /// Locates the bound states lazily, one per item. If the input is invalid, the only item is the
    /// error.
    ///
    /// The setup is built once from the input before the search, so a dependant that changes the
    /// radii or the propagators does not affect it.
    fn calculate(
        &self,
        modified: &mut Modified<Self::P, BoundStateCalcInput>,
        _problem: &Self::P,
    ) -> impl IntoIterator<Item = anyhow::Result<Self::Data>> {
        let get_wave_function = modified.calc_input.get_wave_function;

        let search = dependant_search(&self.registry, &modified.calc_input.dependant, &modified.calc_input.search);
        let prepared = modified.calc_input.setup().and_then(|setup| {
            let (search, p_mod) = search?;
            Ok((search, (modified, p_mod, setup)))
        });

        locate_states(
            prepared,
            |(modified, p_mod, setup), p| {
                modify_from_f64(&mut **p_mod, p);
                p_mod.modify(modified);
                setup.mismatch(&get_w_function(modified))
            },
            move |(modified, p_mod, setup), state| {
                let wave_function = get_wave_function.then(|| {
                    modify_from_f64(&mut **p_mod, state.parameter);
                    p_mod.modify(modified);
                    setup.wave_function(&get_w_function(modified)).into()
                });

                Ok(BoundStateData {
                    nodes: state.nodes,
                    parameter: state.parameter,

                    wave_function,
                })
            },
        )
    }
}

fn get_w_function(modified: &Modified<SingleChanProblem, BoundStateCalcInput>) -> CollisionWFunction<DynInteraction> {
    let converter = atomic_units::units_converter();
    let ids = SingleChanParams::ids();
    let registry = modified.system.param_registry();

    CollisionWFunction::new(
        registry.get(ids.pec).scaled_interactions(*registry.get(ids.pec_scaling)),
        converter.scalar_value(registry.get(ids.mass)),
        converter.scalar_value(&modified.calc_input.energy),
        modified.basis.l,
    )
}

#[derive(Clone, Debug, Serialize)]
struct BoundStateData {
    nodes: u64,
    parameter: f64,

    #[serde(skip_serializing_if = "Option::is_none")]
    wave_function: Option<WaveFunctionData<f64>>,
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
pub enum SingleChanPropagator {
    JohnsonLogDeriv { step: ConstRefStep },
    AiryLogDeriv { step: LinearRefStep },
}

impl SingleChanLogDerivMethod for SingleChanPropagator {
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: Boundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> {
        match self {
            SingleChanPropagator::JohnsonLogDeriv { step } => {
                LogDerivativeMethod { step: step.get_step() }.propagator(boundary, w)
            }
            SingleChanPropagator::AiryLogDeriv { step } => AiryMethod { step: step.get_step() }.propagator(boundary, w),
        }
    }
}

impl SingleChanPropagator {
    fn scale_step(&mut self, scaling: f64) {
        match self {
            SingleChanPropagator::JohnsonLogDeriv { step } => step.scale_step(scaling),
            SingleChanPropagator::AiryLogDeriv { step } => step.scale_step(scaling),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
struct PecScalingInput {
    scaling: f64,
    #[serde(default)]
    scaling_type: PecScalingType,
}

struct ScalingMod<P: Problem, C> {
    scaling: PecScalingInput,
    id: TypedParamId<PecScaling>,
    phantom: PhantomData<(P, C)>,
}

impl<P: Problem, C> ScalingMod<P, C> {
    fn new(scaling: PecScalingInput, id: TypedParamId<PecScaling>) -> Self {
        Self {
            scaling,
            id,
            phantom: PhantomData,
        }
    }
}

impl<P, C> ModifyParam for ScalingMod<P, C>
where
    P: Problem,
    C: Send + Sync,
{
    type P = P;
    type C = C;

    fn prep_modify(&self, _modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        let id = self.id;
        let scaling = self.scaling;

        ModificationAction::ParamModify(
            ParamModifications::new(move |r| {
                r.get_mut(id).modify(scaling.scaling, scaling.scaling_type);

                param_ids![id.vanish()]
            })
            .into_dyn(),
        )
    }

    fn as_number(&self) -> Number {
        Number::from_f64(self.scaling.scaling).unwrap()
    }

    fn mut_number(&mut self, number: Number) {
        let value = number.as_f64().unwrap();
        self.scaling.scaling = value
    }
}
