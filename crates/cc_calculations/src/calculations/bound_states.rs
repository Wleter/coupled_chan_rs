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
use serde::{
    Deserialize,
    Serialize,
};
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::dependence::NamedValue;
use crate::calculations::scattering::{
    Boundary,
    CoupledChanPropagator,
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

/// Returns the iterator locating the states of a search, with `mismatch(context, p)` the matching
/// result at the parameter `p` and `data(context, state)` the output for a located state.
///
/// Both closures share `context` (typically the system and the calculation input, which they set
/// to the parameter), one at a time. If `prepared` is an error, it is the only item.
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
