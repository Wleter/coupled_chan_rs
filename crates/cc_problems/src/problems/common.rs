//! Parts shared by the graph problems: the calculations of a problem scanned over its inputs, and
//! helpers that register Hamiltonian terms of factor operators.

use std::collections::BTreeMap;
use std::sync::Arc;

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
    Input,
    Node,
    RadialTerm,
    SystemBuilder,
    derived,
};
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorSpace,
};
use unit_systems::atomic_units;
use unit_systems::quantities::phys_quantities::{
    MagneticDipole,
    MagneticField,
};
use unit_systems::quantities::{
    PhysQuantity,
    Scalar,
};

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

/// Returns the value of `scalar` in atomic units.
pub fn au<Q: PhysQuantity>(scalar: &Scalar<Q>) -> f64 {
    atomic_units::units_converter().scalar_value(scalar)
}

/// Returns the node of the value of the input `scalar` in atomic units.
pub fn au_node<Q: PhysQuantity + Send + Sync + 'static>(graph: &mut GraphBuilder, scalar: Input<Scalar<Q>>) -> Node<f64> {
    derived!(graph, |scalar| au(&scalar))
}

/// Returns the node of the Zeeman factor `B g` in atomic units.
pub fn zeeman_node(
    graph: &mut GraphBuilder,
    b_field: Input<Scalar<MagneticField>>,
    g: Input<Scalar<MagneticDipole>>,
) -> Node<f64> {
    derived!(graph, |b_field, g| au(&b_field) * au(&g))
}

/// A space and the handles `S` of its factors.
pub type Structure<S> = (Arc<FactorSpace>, S);

/// Registers the asymptotic term `name`: the factor `factor` times the angular blocks of
/// `operator` of the structure in `basis`.
pub fn operator_term<I, S: Send + Sync + 'static>(
    builder: &mut SystemBuilder<I>,
    name: &str,
    factor: Node<f64>,
    (structure, basis): (Node<Structure<S>>, Node<Basis<u32>>),
    operator: impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
) {
    let channels = builder.channels();
    let blocks = builder.graph().derived_no_eq(move |cx| {
        let (_, handles) = &*cx.get(structure);
        let blocks = operator(handles).assemble_blocks(&cx.get(basis));

        cx.get(channels).angular_blocks(blocks)
    });

    builder.asymptotic_term(name, factor, blocks);
}

/// Registers the radial term `spin_rot_coupling`, the operator `operator` (`second_order_so` of the
/// structure) times [`spin_spin_curve`] of the inputs `spin_spin` and `spin_orbit`.
///
/// Returns the node of whether the system has the term, i.e. at least one of its two parts.
pub fn spin_spin_term<I, S: Send + Sync + 'static>(
    builder: &mut SystemBuilder<I>,
    (structure, basis): (Node<Structure<S>>, Node<Basis<u32>>),
    (spin_spin, spin_orbit): (Input<bool>, Input<Option<Interactions>>),
    operator: impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
) -> Node<bool> {
    let graph = builder.graph();
    let included = derived!(graph, |spin_spin, spin_orbit| *spin_spin || spin_orbit.is_some());
    let masking = derived!(graph, no_eq, |structure, basis, included| {
        let (_, handles) = &*structure;
        included.then(|| Arc::new(operator(handles).assemble(&basis)))
    });
    let term = derived!(graph, no_eq, |masking, spin_spin, spin_orbit| {
        let curve = spin_spin_curve(*spin_spin, Option::as_ref(&spin_orbit));

        (masking.iter().zip(curve))
            .map(|(masking, curve)| RadialTerm {
                name: "spin_rot_coupling".into(),
                masking: Arc::clone(masking),
                curve,
            })
            .collect::<Vec<_>>()
    });
    builder.radial_terms(term);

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

/// Registers the hyperfine and Zeeman terms of an atom with parameters `params`, named
/// `{prefix}.hifi`, `{prefix}.zeeman_e` and `{prefix}.zeeman_n`, from the operators
/// `(hifi, zeeman_e, zeeman_n)` of the atom.
pub fn register_atom<I, S: Send + Sync + 'static>(
    builder: &mut SystemBuilder<I>,
    nodes: (Node<Structure<S>>, Node<Basis<u32>>),
    prefix: &str,
    (params, b_field): (AtomParamsInputs, Input<Scalar<MagneticField>>),
    (hifi, zeeman_e, zeeman_n): (
        impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
        impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
        impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
    ),
) {
    let graph = builder.graph();
    let AtomParamsInputs { a_hifi, g_e, g_n } = params;
    let hifi_factor = au_node(graph, a_hifi);
    let zeeman_e_factor = zeeman_node(graph, b_field, g_e);
    let zeeman_n_factor = zeeman_node(graph, b_field, g_n);

    operator_term(builder, &format!("{prefix}.hifi"), hifi_factor, nodes, hifi);
    operator_term(builder, &format!("{prefix}.zeeman_e"), zeeman_e_factor, nodes, zeeman_e);
    operator_term(builder, &format!("{prefix}.zeeman_n"), zeeman_n_factor, nodes, zeeman_n);
}
