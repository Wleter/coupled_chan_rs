//! Calculations on problem systems built on a graph ([`cc_system`]).
//!
//! A [`Problem`] builds a [`System`](cc_system::System) from its basis recipe and
//! parameters, both graph inputs, and lists its calculations; every problem is a [`DynProblem`]
//! for the problem selection, which runs it from a JSON [`ProblemInput`]. A [`SingleCalc`]
//! evaluates once on a system, and [`DependenceCalc`] or [`DatasetCalc`] runs it once or over a
//! grid of values set by named modifiers ([`ModifierRegistry`]), writing JSON lines or a dataset.
//! Modifiers only change inputs of the system or of the calculation, so a grid point applies all of
//! them before anything is recomputed.

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

pub mod calculations;
pub mod dataset;
pub mod dependence;
pub mod grid;
pub mod modifier;
mod potential_scalings;
pub mod problem;
#[cfg(test)]
mod toy;

pub use calculations::adiabats::{
    AdiabatsCalc,
    adiabats_mods,
};
pub use calculations::bound_states::{
    BoundStatesCalc,
    bound_states_mods,
    bound_states_search_mods,
};
pub use calculations::collision_w_matrix;
pub use calculations::hamiltonian_terms::{
    HamiltonianTermsCalc,
    TermsData,
    hamiltonian_terms_mods,
};
pub use calculations::levels::EnergyLevelsCalc;
pub use calculations::resonances::ResonancesCalc;
pub use calculations::scattering::{
    ScatteringCalc,
    scattering_mods,
};
pub use dataset::{
    DatasetCalc,
    Record,
};
pub use dependence::{
    DependenceCalc,
    SingleCalc,
};
pub use modifier::{
    GridValue,
    ModifierRecipe,
    ModifierRegistry,
    Modify,
};
pub use potential_scalings::{
    pec_scaling_recipe,
    pes_scaling_recipe,
};
pub use problem::{
    Calc,
    Calculations,
    DynCalc,
    DynProblem,
    Inputs,
    Problem,
    ProblemInput,
    ProblemInputs,
};

pub trait InputData: DeserializeOwned + Clone + JsonSchema + Send + Sync {}
impl<T: DeserializeOwned + Clone + JsonSchema + Send + Sync> InputData for T {}
