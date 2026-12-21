//! Calculations on problem systems built on a graph ([`cc_system::graph`]).
//!
//! A [`Problem`] builds a [`System`](cc_system::graph::System) from its basis recipe and
//! parameters, both graph inputs, and lists its calculations; [`GraphProblem`] makes it a
//! [`DynProblem`](crate::problems::DynProblem) for the problem selection. A [`SingleCalc`]
//! evaluates once on a system, and [`DependenceCalc`] runs it once or over a grid of values set
//! by named modifiers ([`ModifierRegistry`]). Modifiers only change inputs of the system or of
//! the calculation, so a grid point applies all of them before anything is recomputed.

mod bound_states;
mod calculations;
mod dependence;
mod modifier;
mod potential_scalings;
mod problem;
pub mod single_channel;
#[cfg(test)]
mod toy;

pub use bound_states::{
    BoundStatesCalc,
    ResonancesCalc,
    bound_states_mods,
    bound_states_search_mods,
};
pub use calculations::{
    AdiabatsCalc,
    EnergyLevelsCalc,
    HamiltonianTermsCalc,
    ScatteringCalc,
    TermsData,
    adiabats_mods,
    collision_w_matrix,
    hamiltonian_terms_mods,
    scattering_mods,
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
    GraphProblem,
    Inputs,
    Problem,
    ProblemInputs,
};
