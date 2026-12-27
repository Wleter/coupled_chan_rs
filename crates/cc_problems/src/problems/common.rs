//! Parts shared by the graph problems: the calculations of a problem scanned over its inputs, and
//! helpers for the terms and states of atoms.

use std::collections::BTreeMap;

use atomic_systems::atom::{
    AtomEigenstate,
    AtomFactors,
    AtomRecipe,
    atom_eigenstates,
};
use atomic_systems::atom_operators::AtomParamsInputs;
use atomic_systems::diatom::spin_spin_curve;
use atomic_systems::interactions::Interactions;
use cc_calculations::calculations::bound_states::BoundStateCalcInput;
use cc_calculations::calculations::reactive_scattering::{
    ReactiveScatteringCalc,
    reactive_scattering_mods,
};
use cc_calculations::{
    AdiabatsCalc,
    BoundStatesCalc,
    Calculations,
    DependenceCalc,
    EnergyLevelsCalc,
    HamiltonianTermsCalc,
    ModifierRegistry,
    Problem,
    ProblemInputs,
    ResonancesCalc,
    ScatteringCalc,
    adiabats_mods,
    bound_states_mods,
    bound_states_search_mods,
    hamiltonian_terms_mods,
    scattering_mods,
};
use cc_system::{
    GraphBuilder,
    HamiltonianBuilder,
    Input,
    Node,
    au,
    derived,
};
use hilbert_space::factor_operator::FactorOperator;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::MagneticField;

/// A problem scanned over its inputs, by the modifiers of its inputs.
pub trait ScanProblem: Problem {
    /// Returns the modifiers of the basis recipe.
    fn basis_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C>;

    /// Returns the modifiers of the parameters.
    fn params_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C>;

    /// Returns the modifiers of the parameters that bound-state searches may vary, besides the
    /// energy.
    ///
    /// A search brackets states by their node count, so it needs parameters on which the phase
    /// integrals depend monotonically, e.g. a magnetic field or a full scaling of the potentials.
    fn bound_search_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C>;

    /// Returns the modifiers of the parameters that the energy levels are scanned over.
    fn levels_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C>;
}

/// Returns the calculations of the problem `P` with its modifiers:
///
/// - `hamiltonian terms`, `adiabats scan`: with the modifiers of their calculation only;
/// - `levels scan`: over [`ScanProblem::levels_mods`];
/// - `scattering scan`, `bound states scan`: over the basis, the parameters and their calculation
///   inputs;
/// - `resonances scan`: over the basis and the parameters.
///
/// Bound states and resonances search over [`ScanProblem::bound_search_mods`] and the energy.
pub fn scan_calculations<P: ScanProblem>() -> Calculations<P> {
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

/// Registers the radial term `spin_rot_coupling`, the operator `operator` (`second_order_so` of the
/// structure) times [`spin_spin_curve`] of the inputs `spin_spin` and `spin_orbit`.
///
/// Returns the node of whether the system has the term, i.e. at least one of its two parts.
pub fn spin_spin_term<I, S: Send + Sync + 'static>(
    builder: &mut HamiltonianBuilder<I, S>,
    (spin_spin, spin_orbit): (Input<bool>, Input<Option<Interactions>>),
    operator: impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
) -> Node<bool> {
    let graph = builder.graph();
    let included = derived!(graph, |spin_spin, spin_orbit| *spin_spin || spin_orbit.is_some());
    // a family of one term or none
    let terms = derived!(graph, |included| vec![(); usize::from(*included)]);
    let curves = derived!(graph, no_eq, |spin_spin, spin_orbit| {
        Vec::from_iter(spin_spin_curve(*spin_spin, Option::as_ref(&spin_orbit)))
    });
    builder.radial_family(terms, |()| "spin_rot_coupling".into(), curves, move |s, ()| operator(s));

    included
}

/// Returns the node of the eigenstates of the separated atom `recipe` with parameters `params`.
pub fn atom_eigenstates_node(
    graph: &mut GraphBuilder,
    recipe: Node<AtomRecipe>,
    params: AtomParamsInputs,
    b_field: Input<Scalar<MagneticField>>,
) -> Node<Vec<AtomEigenstate>> {
    let AtomParamsInputs { a_hifi, g_e, g_n } = params;

    derived!(graph, no_eq, |recipe, a_hifi, g_e, g_n, b_field| {
        let b_field = au(&b_field);
        let factors = AtomFactors {
            hifi: au(&a_hifi),
            zeeman_e: b_field * au(&g_e),
            zeeman_n: b_field * au(&g_n),
        };

        atom_eigenstates(&recipe, factors)
    })
}
