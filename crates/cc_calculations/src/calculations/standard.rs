//! The calculations of a multi-channel problem, scanned over its inputs.

use std::collections::BTreeMap;

use crate::calculations::adiabats::{
    AdiabatsCalc,
    adiabats_mods,
};
use crate::calculations::bound_states::{
    BoundStateCalcInput,
    BoundStatesCalc,
    bound_states_mods,
    bound_states_search_mods,
};
use crate::calculations::hamiltonian_terms::{
    HamiltonianTermsCalc,
    hamiltonian_terms_mods,
};
use crate::calculations::levels::EnergyLevelsCalc;
use crate::calculations::reactive_scattering::{
    ReactiveScatteringCalc,
    reactive_scattering_mods,
};
use crate::calculations::resonances::ResonancesCalc;
use crate::calculations::scattering::{
    ScatteringCalc,
    scattering_mods,
};
use crate::dependence::DependenceCalc;
use crate::problem::{
    Calculations,
    Problem,
};

/// Returns the calculations of the problem `P` with its modifiers:
///
/// - `hamiltonian terms`, `adiabats scan`: with the modifiers of their calculation only;
/// - `levels scan`: over [`Problem::levels_mods`];
/// - `scattering scan`, `reactive scattering scan`, `bound states scan`: over the basis, the
///   parameters and their calculation inputs;
/// - `resonances scan`: over the basis and the parameters.
///
/// Bound states and resonances search over [`Problem::bound_search_mods`] and the energy.
pub fn standard_calculations<P: Problem>() -> Calculations<P> {
    let search = || P::bound_search_mods().extend(bound_states_search_mods());
    let bound_states = BoundStatesCalc::new(search());
    let resonances = ResonancesCalc::new(BoundStatesCalc::new(search()));

    BTreeMap::from([
        (
            "hamiltonian terms".into(),
            Box::new(DependenceCalc::new(HamiltonianTermsCalc, hamiltonian_terms_mods())) as _,
        ),
        (
            "levels scan".into(),
            Box::new(DependenceCalc::new(EnergyLevelsCalc, P::levels_mods())) as _,
        ),
        (
            "adiabats scan".into(),
            Box::new(DependenceCalc::new(AdiabatsCalc, adiabats_mods())) as _,
        ),
        (
            "scattering scan".into(),
            Box::new(DependenceCalc::new(
                ScatteringCalc,
                P::basis_mods().extend(P::params_mods()).extend(scattering_mods()),
            )) as _,
        ),
        (
            "reactive scattering scan".into(),
            Box::new(DependenceCalc::new(
                ReactiveScatteringCalc::new(),
                P::basis_mods().extend(P::params_mods()).extend(reactive_scattering_mods()),
            )) as _,
        ),
        (
            "bound states scan".into(),
            Box::new(DependenceCalc::new(
                bound_states,
                P::basis_mods::<BoundStateCalcInput>()
                    .extend(P::params_mods())
                    .extend(bound_states_mods()),
            )) as _,
        ),
        (
            "resonances scan".into(),
            Box::new(DependenceCalc::new(resonances, P::basis_mods().extend(P::params_mods()))) as _,
        ),
    ])
}
