//! Helpers shared by the problems, for the terms and states of atoms.

use atomic_systems::atom::{
    AtomEigenstate,
    AtomFactors,
    AtomRecipe,
    atom_eigenstates,
};
use atomic_systems::atom_operators::AtomParamsInputs;
use atomic_systems::diatom::spin_spin_curve;
use atomic_systems::interactions::Interactions;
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
