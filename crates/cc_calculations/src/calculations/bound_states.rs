use std::cell::RefCell;
use std::rc::Rc;

use coupled_chan::bound::{
    self,
    BoundRegion,
    BoundSearch,
    BoundSetup,
    BoundState,
    Mismatch,
    NodeRange,
    SearchMethod,
    StateOrder,
};
use coupled_chan::coupling::{
    Asymptote,
    CollisionParams,
    CollisionWMatrix,
};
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

use crate::calculations::dependence::NamedValue;
use crate::calculations::modifications::{
    FloatCalcMod,
    ModifyParam,
    ModifyRegistry,
    ScalarCalcMod,
};
use crate::calculations::scattering::{
    Boundary,
    CoupledChanPropagator,
};
use crate::calculations::{
    Modified,
    SingleCalc,
};
use crate::modify_recipe;
use crate::problems::Problem;
use cc_system::parameters::TypedParamId;
use cc_system::{
    Coupling,
    System,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RegionParams {
    pub min: NamedValue,
    pub max: NamedValue,
    pub err: NamedValue,
}

impl RegionParams {
    pub fn is_compatible(&self) -> bool {
        self.min.name == self.max.name && self.max.name == self.err.name
    }
}

/// The input of a bound-state calculation.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct BoundStateCalcInput {
    #[serde(default)]
    pub entrance: usize,
    #[serde(default)]
    pub energy: Scalar<Energy>,

    pub dependant: RegionParams,

    #[serde(default)]
    pub boundaries: (Boundary, Boundary),
    pub r_min: Scalar<Length>,
    pub r_match: Scalar<Length>,
    pub r_max: Scalar<Length>,

    /// Coupled channel propagator to use,
    /// inwards propagation can be overridden by
    /// optional `propagator_in` field.
    pub propagator: CoupledChanPropagator,
    #[serde(default)]
    /// Optional overwrite of coupled channel propagator for inwards propagation
    pub propagator_in: Option<CoupledChanPropagator>,

    #[serde(default)]
    pub get_occupations: bool,
    #[serde(default)]
    pub get_wave_function: bool,

    #[serde(flatten)]
    pub search: BoundSearchSettings,
}

impl BoundStateCalcInput {
    /// Returns the matching setup: the region in atomic units, `propagator` outwards and
    /// `propagator_in` (or `propagator`) inwards.
    ///
    /// # Errors
    ///
    /// Returns an error if the radii are not finite and increasing.
    pub fn setup(&self) -> anyhow::Result<BoundSetup<CoupledChanPropagator>> {
        let region = bound_region([&self.r_min, &self.r_match, &self.r_max], &self.boundaries)?;
        let inwards = self.propagator_in.as_ref().unwrap_or(&self.propagator).clone();

        Ok(BoundSetup::new(region, self.propagator.clone(), inwards))
    }
}

/// Returns the bound-state region with the radii `r_min`, `r_match`, `r_max` in atomic units and
/// the inner and outer `boundaries`.
///
/// # Errors
///
/// Returns an error if the radii are not finite and increasing.
pub fn bound_region(radii: [&Scalar<Length>; 3], boundaries: &(Boundary, Boundary)) -> anyhow::Result<BoundRegion> {
    let converter = atomic_units::units_converter();
    let [r_min, r_match, r_max] = radii.map(|r| converter.scalar_value(r));

    Ok(BoundRegion::new(r_min, r_match, r_max)?.with_boundaries(boundaries.0.condition(), boundaries.1.condition()))
}

pub fn bound_states_calc_mods<P: Problem + 'static>() -> ModifyRegistry<P, BoundStateCalcInput> {
    ModifyRegistry::from([
        (
            "energy",
            modify_recipe!(|e| ScalarCalcMod::new(e, |r: &mut BoundStateCalcInput, v| r.energy = v)),
        ),
        (
            "r_min",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.r_min = v)),
        ),
        (
            "r_match",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.r_match = v)),
        ),
        (
            "r_max",
            modify_recipe!(|x| ScalarCalcMod::new(x, |r: &mut BoundStateCalcInput, v| r.r_max = v)),
        ),
        (
            "step_scaling",
            modify_recipe!(|x| FloatCalcMod::new(x, |r: &mut BoundStateCalcInput, v| {
                r.propagator.scale_step(v);
                if let Some(prop) = &mut r.propagator_in {
                    prop.scale_step(v);
                }
            })),
        ),
    ])
}

pub fn bound_states_calc_search_mods<P: Problem + 'static>() -> ModifyRegistry<P, BoundStateCalcInput> {
    ModifyRegistry::from([(
        "energy",
        modify_recipe!(|e| ScalarCalcMod::new(e, |r: &mut BoundStateCalcInput, v| r.energy = v)),
    )])
}

/// The input settings of a bound-state search, see [`BoundSearch`].
#[derive(Clone, Debug, Default, Deserialize, schemars::JsonSchema)]
pub struct BoundSearchSettings {
    #[serde(default)]
    pub node_monotony: NodeMonotony,
    #[serde(default)]
    pub node_range: Option<NodeRangeTarget>,
    #[serde(default)]
    pub search_method: BoundSearchMethod,
}

impl BoundSearchSettings {
    /// Returns the search for the states between the parameters `range` with these settings.
    ///
    /// # Errors
    ///
    /// Returns an error if `range` is not finite or `tolerance` is not finite and positive.
    pub fn search(&self, range: [f64; 2], tolerance: f64) -> anyhow::Result<BoundSearch> {
        let mut search = BoundSearch::new(range, tolerance)?
            .with_method(self.search_method.into())
            .with_order(self.node_monotony.into());
        if let Some(node_range) = self.node_range {
            search = search.with_node_range(node_range.into());
        }

        Ok(search)
    }
}

/// The order of the located states, see [`StateOrder`].
#[derive(Debug, Default, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum NodeMonotony {
    Decreasing,
    #[default]
    Increasing,
}

impl From<NodeMonotony> for StateOrder {
    fn from(value: NodeMonotony) -> Self {
        match value {
            NodeMonotony::Decreasing => StateOrder::Descending,
            NodeMonotony::Increasing => StateOrder::Ascending,
        }
    }
}

/// The search method, see [`SearchMethod`]; `Brent` holds the iteration limit.
#[derive(Debug, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum BoundSearchMethod {
    Brent(u32),
    Bisection,
}

impl Default for BoundSearchMethod {
    fn default() -> Self {
        Self::Brent(30)
    }
}

impl From<BoundSearchMethod> for SearchMethod {
    fn from(value: BoundSearchMethod) -> Self {
        match value {
            BoundSearchMethod::Brent(max_iter) => SearchMethod::Brent { max_iter },
            BoundSearchMethod::Bisection => SearchMethod::Bisection,
        }
    }
}

/// The node counts searched for, see [`NodeRange`].
#[derive(Clone, Debug, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum NodeRangeTarget {
    Range(u64, u64),
    BottomRange(u64),
    TopRange(u64),
}

impl From<NodeRangeTarget> for NodeRange {
    fn from(value: NodeRangeTarget) -> Self {
        match value {
            NodeRangeTarget::Range(min, max) => NodeRange::Between(min, max),
            NodeRangeTarget::BottomRange(count) => NodeRange::Lowest(count),
            NodeRangeTarget::TopRange(count) => NodeRange::Highest(count),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BoundStateData {
    pub nodes: u64,
    pub parameter: f64,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub occupations: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wave_function: Option<WaveFunctionData<Vec<f64>>>,
}

/// The serialised form of a [`bound::WaveFunction`].
#[derive(Debug, Clone, Serialize)]
pub struct WaveFunctionData<T> {
    pub distances: Vec<f64>,
    pub values: Vec<T>,
}

impl<T> From<bound::WaveFunction<T>> for WaveFunctionData<T> {
    fn from(value: bound::WaveFunction<T>) -> Self {
        Self {
            distances: value.distances,
            values: value.values,
        }
    }
}

pub struct BoundStateCalc<P: Problem> {
    pub mass: TypedParamId<Scalar<Mass>>,
    pub registry: ModifyRegistry<P, BoundStateCalcInput>,
}

impl<P: Problem> BoundStateCalc<P> {
    pub fn new(mass: TypedParamId<Scalar<Mass>>, registry: ModifyRegistry<P, BoundStateCalcInput>) -> Self {
        Self { mass, registry }
    }
}

impl<P> SingleCalc for BoundStateCalc<P>
where
    P: Problem,
{
    type P = P;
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
    /// radii or the propagators (`r_min`, `r_match`, `r_max`, `step_scaling`) does not affect it.
    fn calculate(
        &self,
        modified: &mut Modified<P, BoundStateCalcInput>,
        _problem: &P,
    ) -> impl IntoIterator<Item = anyhow::Result<Self::Data>> {
        let outputs = StateOutputs::of(modified.calc_input);
        let search = dependant_search(&self.registry, &modified.calc_input.dependant, &modified.calc_input.search);
        let prepared = modified.calc_input.setup().and_then(|setup| {
            let (search, p_mod) = search?;
            Ok((
                search,
                Evaluator {
                    calc: self,
                    modified,
                    p_mod,
                    setup,
                },
            ))
        });

        locate_states(
            prepared,
            |evaluator, p| {
                let w_matrix = evaluator.w_matrix(p);
                evaluator.setup.mismatch(&w_matrix)
            },
            move |evaluator, state| {
                outputs.data(state, || {
                    let w_matrix = evaluator.w_matrix(state.parameter);
                    Ok(evaluator.setup.wave_function(&w_matrix, state.nodes))
                })
            },
        )
    }
}

/// The outputs of a located state that a bound-state input asks for besides its parameter.
#[derive(Clone, Copy, Debug)]
pub struct StateOutputs {
    pub occupations: bool,
    pub wave_function: bool,
}

impl StateOutputs {
    /// Returns the outputs `input` asks for.
    pub fn of(input: &BoundStateCalcInput) -> Self {
        Self {
            occupations: input.get_occupations,
            wave_function: input.get_wave_function,
        }
    }

    /// Returns the data of `state`, calling `wave_function` for its wave function (see
    /// [`BoundSetup::wave_function`]) only if an output needs it; `None` from it (no matching
    /// eigenvalue for the state) is an error.
    pub fn data(
        self,
        state: BoundState,
        wave_function: impl FnOnce() -> anyhow::Result<Option<bound::WaveFunction<Vec<f64>>>>,
    ) -> anyhow::Result<BoundStateData> {
        let mut occupations = None;
        let mut wave = None;

        if self.occupations || self.wave_function {
            let function = wave_function()?.ok_or_else(|| {
                anyhow::anyhow!(
                    "no matching eigenvalue for the state with {} nodes at {}",
                    state.nodes,
                    state.parameter
                )
            })?;

            if self.occupations {
                occupations = Some(function.occupations())
            }
            if self.wave_function {
                wave = Some(function.into())
            }
        }

        Ok(BoundStateData {
            nodes: state.nodes,
            parameter: state.parameter,

            occupations,
            wave_function: wave,
        })
    }
}

/// Returns the search over the range of the `dependant` parameter, to within its `|err|`, and the
/// modification setting it.
///
/// # Errors
///
/// Returns an error if the dependant fields name different parameters, the parameter is not in
/// `registry`, or the search settings are invalid (see [`BoundSearchSettings::search`]).
pub fn dependant_search<P: Problem, C>(
    registry: &ModifyRegistry<P, C>,
    dependant: &RegionParams,
    settings: &BoundSearchSettings,
) -> anyhow::Result<(BoundSearch, Box<dyn ModifyParam<P = P, C = C>>)> {
    anyhow::ensure!(dependant.is_compatible(), "incompatible dependant fields in calc input");
    let modifier = registry
        .0
        .get(&dependant.err.name)
        .ok_or_else(|| anyhow::anyhow!("unknown dependant {}", dependant.err.name))?;

    let range = [&dependant.min, &dependant.max].map(|bound| modify_to_f64(&*(modifier.recipe)(bound.value.clone())));
    let p_mod = (modifier.recipe)(dependant.err.value.clone());
    let tolerance = modify_to_f64(&*p_mod).abs();

    Ok((settings.search(range, tolerance)?, p_mod))
}

/// Returns the iterator locating the states of a search, with `mismatch(context, p)` the matching
/// result at the parameter `p` and `data(context, state)` the output for a located state.
///
/// Both closures share `context` (typically the modified problem, which they set to the
/// parameter), one at a time. If `prepared` is an error, it is the only item.
pub fn locate_states<S, M, D>(
    prepared: anyhow::Result<(BoundSearch, S)>,
    mut mismatch: impl FnMut(&mut S, f64) -> M,
    mut data: impl FnMut(&mut S, BoundState) -> anyhow::Result<D>,
) -> impl Iterator<Item = anyhow::Result<D>>
where
    M: Mismatch,
{
    let (error, states) = match prepared {
        Ok((search, context)) => {
            let context = Rc::new(RefCell::new(context));
            let states = {
                let context = Rc::clone(&context);
                search.find(move |p| mismatch(&mut context.borrow_mut(), p))
            };

            (None, Some(states.map(move |state| data(&mut context.borrow_mut(), state?))))
        }
        Err(error) => (Some(error), None),
    };

    error.map(Err).into_iter().chain(states.into_iter().flatten())
}

impl<P> BoundStateCalc<P>
where
    P: Problem,
{
    fn get_w_matrix(&self, system: &mut System, input: &BoundStateCalcInput) -> CollisionWMatrix<Coupling> {
        let converter = atomic_units::units_converter();

        let blocks = system.angular_blocks();
        let collision_params = CollisionParams {
            mass: converter.scalar_value(system.param_registry().get(self.mass)),
            energy: converter.scalar_value(&input.energy),
            entrance: input.entrance,
        };
        let asymptote = Asymptote::new_angular_blocks(blocks, collision_params);

        CollisionWMatrix::new(system.coupling(), asymptote)
    }
}

/// The context of [`BoundStateCalc::calculate`]: sets the dependant and builds `W` for it.
struct Evaluator<'c, 'm, 'a, P: Problem> {
    calc: &'c BoundStateCalc<P>,
    modified: &'m mut Modified<'a, P, BoundStateCalcInput>,
    p_mod: Box<dyn ModifyParam<P = P, C = BoundStateCalcInput>>,
    setup: BoundSetup<CoupledChanPropagator>,
}

impl<P: Problem> Evaluator<'_, '_, '_, P> {
    /// Returns `W` with the dependant set to `parameter`.
    fn w_matrix(&mut self, parameter: f64) -> CollisionWMatrix<Coupling> {
        modify_from_f64(&mut *self.p_mod, parameter);
        self.p_mod.modify(self.modified);

        self.calc.get_w_matrix(self.modified.system, self.modified.calc_input)
    }
}

pub fn modify_from_f64<P: Problem, C>(modify: &mut dyn ModifyParam<P = P, C = C>, value: f64) {
    modify.mut_number(Number::from_f64(value).unwrap())
}

pub fn modify_to_f64<P: Problem, C>(value: &dyn ModifyParam<P = P, C = C>) -> f64 {
    value.as_number().as_f64().unwrap()
}
