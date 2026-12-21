//! Calculations on problem systems built on a graph ([`cc_system`]).
//!
//! A [`Problem`] builds a [`System`](cc_system::System) from its basis recipe and
//! parameters, both graph inputs, and lists its calculations; [`GraphProblem`] makes it a
//! [`DynProblem`](crate::problems::DynProblem) for the problem selection. A [`SingleCalc`]
//! evaluates once on a system, and [`DependenceCalc`] runs it once or over a grid of values set
//! by named modifiers ([`ModifierRegistry`]). Modifiers only change inputs of the system or of
//! the calculation, so a grid point applies all of them before anything is recomputed.

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

pub mod calculations;
mod dependence;
mod graph;
mod modifier;
mod potential_scalings;
mod problem;
pub mod problems;
#[cfg(test)]
mod toy;

pub use dependence::{
    DependenceCalc,
    SingleCalc,
};
pub use graph::{
    AdiabatsCalc,
    BoundStatesCalc,
    EnergyLevelsCalc,
    HamiltonianTermsCalc,
    ResonancesCalc,
    ScatteringCalc,
    TermsData,
    adiabats_mods,
    bound_states_mods,
    bound_states_search_mods,
    collision_w_matrix,
    hamiltonian_terms_mods,
    scattering_mods,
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
    GraphProblem,
    Inputs,
    Problem,
    ProblemInputs,
};

pub trait InputData: DeserializeOwned + Clone + JsonSchema + Send + Sync {}
impl<T: DeserializeOwned + Clone + JsonSchema + Send + Sync> InputData for T {}
