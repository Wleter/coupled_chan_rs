//! `diatom in B field`: two atoms with hyperfine structure in a magnetic field, coupled by
//! potential curves of their total electronic spin and by the spin–spin dipole interaction.
//!
//! The states are `|(s_a s_b) S M_S⟩|(i_a i_b) I M_I⟩|l m_l⟩` ([`CoupledSIDiatom`]), optionally of
//! a fixed total projection and parity of `l`, and of the exchange symmetry of identical atoms
//! for a homonuclear recipe; blocked by `l`.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{
    Result,
    ensure,
};
use atomic_systems::atom_operators::{
    AtomParams,
    AtomParamsInputs,
};
use atomic_systems::diatom::{
    Atom,
    CoupledSIDiatom,
    DiatomRecipe,
    DiatomStructure,
    spin_spin_curve,
};
use atomic_systems::interactions::pec::{
    PecPolarizationScalings,
    PecPolarizations,
};
use atomic_systems::interactions::{
    Interactions,
    SpinConfiguration,
};
use cc_calculations::calculations::bound_states::BoundStateCalcInput;
use cc_calculations::graph::{
    AdiabatsCalc,
    BoundStatesCalc,
    Calculations,
    DependenceCalc,
    EnergyLevelsCalc,
    HamiltonianTermsCalc,
    Inputs,
    ModifierRecipe,
    ModifierRegistry,
    Problem,
    ProblemInputs,
    ResonancesCalc,
    ScatteringCalc,
    adiabats_mods,
    bound_states_mods,
    bound_states_search_mods,
    hamiltonian_terms_mods,
    pec_scaling_recipe,
    scattering_mods,
};
use cc_system::graph::{
    Channels,
    GraphBuilder,
    GraphParameters,
    Input,
    Node,
    RadialTerm,
    System,
    SystemBuilder,
    derived,
};
use cc_system::orbital_basis::{
    OrbitalParity,
    OrbitalRecipe,
};
use coupled_chan::coupling::AngularBlocks;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorSpace,
};
use serde::Deserialize;
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::{
    SpinMagLike,
    get_spin_pair_magnitudes,
};
use unit_systems::atomic_units;
use unit_systems::quantities::phys_quantities::{
    MagneticField,
    Mass,
};
use unit_systems::quantities::{
    PhysQuantity,
    Scalar,
};

/// The basis recipe: the atoms, the orbital angular momenta and the selected states.
#[derive(Clone, Debug, Deserialize, GraphParameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DiatomInBFieldBasis {
    #[serde(flatten)]
    pub recipe: DiatomRecipe,
    /// total projection of the selected states, all if absent
    #[serde(default)]
    #[schemars(with = "Option<atomic_systems::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
    /// parity of `l` of the selected states
    #[serde(default)]
    pub l_parity: OrbitalParity,
}

/// The parameters of the Hamiltonian.
#[derive(Clone, Debug, Deserialize, GraphParameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DiatomInBFieldParams {
    #[serde(default)]
    pub b_field: Scalar<MagneticField>,
    #[parameter(nested)]
    #[serde(default)]
    pub atom_a: AtomParams,
    #[parameter(nested)]
    #[serde(default)]
    pub atom_b: AtomParams,

    pub red_mass: Scalar<Mass>,

    /// potential curves of the total electronic spins
    pub pecs: PecPolarizations,
    #[serde(default)]
    pub scalings: PecPolarizationScalings,

    /// effective second-order spin–orbit curve, added to the spin–spin dipole term
    #[serde(default)]
    pub spin_orbit: Option<Interactions>,
}

type DiatomInputs = ProblemInputs<DiatomInBFieldProblem>;

/// The modifier of the orbital recipe, `l`.
pub fn diatom_in_b_field_basis_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
    ModifierRegistry::new().with(
        "l",
        ModifierRecipe::update_input(
            |i: &DiatomInputs| i.basis.recipe,
            |recipe: &mut DiatomRecipe, l: &OrbitalRecipe| recipe.l = *l,
        ),
    )
}

/// The modifiers of the parameters: `magnetic_field`, `red_mass` and `pec_scaling`.
pub fn diatom_in_b_field_params_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
    ModifierRegistry::new()
        .with("magnetic_field", magnetic_field())
        .with("red_mass", ModifierRecipe::set_input(|i: &DiatomInputs| i.params.red_mass))
        .with(
            "pec_scaling",
            pec_scaling_recipe(|i: &DiatomInputs| (i.params.pecs, i.params.scalings)),
        )
}

fn magnetic_field<C: 'static>() -> ModifierRecipe<DiatomInputs, C> {
    ModifierRecipe::set_input(|i: &DiatomInputs| i.params.b_field)
}

pub struct DiatomInBFieldProblem {
    calculations: Calculations<Self>,
}

impl Default for DiatomInBFieldProblem {
    fn default() -> Self {
        Self::new()
    }
}

impl DiatomInBFieldProblem {
    pub fn new() -> Self {
        let search = || diatom_in_b_field_params_mods().extend(bound_states_search_mods());
        let bound_states = BoundStatesCalc::new(search());
        let resonances = ResonancesCalc::new(BoundStatesCalc::new(search()));

        let calculations: Calculations<Self> = BTreeMap::from([
            (
                "hamiltonian terms".into(),
                Box::new(DependenceCalc::new(HamiltonianTermsCalc, hamiltonian_terms_mods())) as _,
            ),
            (
                "levels scan".into(),
                Box::new(DependenceCalc::new(
                    EnergyLevelsCalc,
                    ModifierRegistry::new().with("magnetic_field", magnetic_field()),
                )) as _,
            ),
            (
                "adiabats scan".into(),
                Box::new(DependenceCalc::new(AdiabatsCalc, adiabats_mods())) as _,
            ),
            (
                "scattering scan".into(),
                Box::new(DependenceCalc::new(
                    ScatteringCalc,
                    diatom_in_b_field_basis_mods()
                        .extend(diatom_in_b_field_params_mods())
                        .extend(scattering_mods()),
                )) as _,
            ),
            (
                "bound states scan".into(),
                Box::new(DependenceCalc::new(
                    bound_states,
                    diatom_in_b_field_basis_mods::<BoundStateCalcInput>()
                        .extend(diatom_in_b_field_params_mods())
                        .extend(bound_states_mods()),
                )) as _,
            ),
            (
                "resonances scan".into(),
                Box::new(DependenceCalc::new(
                    resonances,
                    diatom_in_b_field_basis_mods().extend(diatom_in_b_field_params_mods()),
                )) as _,
            ),
        ]);

        Self { calculations }
    }
}

/// Returns the total electronic spins of the atoms of `recipe`.
fn total_spins(recipe: &DiatomRecipe) -> Vec<HalfU32> {
    get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s])
        .into_iter()
        .map(|s_tot| s_tot.s())
        .collect()
}

/// Returns the value of `scalar` in atomic units.
fn au<Q: PhysQuantity>(scalar: &Scalar<Q>) -> f64 {
    atomic_units::units_converter().scalar_value(scalar)
}

/// The space of the diatom and the handles of its factors.
type Structure = (Arc<FactorSpace>, CoupledSIDiatom);

/// Returns the node of the angular blocks of the operator `operator` of the diatom in `basis`.
fn blocks(
    graph: &mut GraphBuilder,
    structure: Node<Structure>,
    basis: Node<Basis<u32>>,
    channels: Node<Channels>,
    operator: impl Fn(&CoupledSIDiatom) -> FactorOperator + Send + Sync + 'static,
) -> Node<AngularBlocks> {
    graph.derived_no_eq(move |cx| {
        let (_, diatom) = &*cx.get(structure);
        let blocks = operator(diatom).assemble_blocks(&cx.get(basis));

        cx.get(channels).angular_blocks(blocks)
    })
}

/// Registers the hyperfine and Zeeman terms of `atom`, named `{prefix}.hifi`,
/// `{prefix}.zeeman_e` and `{prefix}.zeeman_n`.
fn register_atom(
    builder: &mut SystemBuilder<DiatomInputs>,
    (structure, basis): (Node<Structure>, Node<Basis<u32>>),
    atom: Atom,
    prefix: &str,
    params: AtomParamsInputs,
    b_field: Input<Scalar<MagneticField>>,
) {
    let channels = builder.channels();
    let graph = builder.graph();

    let AtomParamsInputs { a_hifi, g_e, g_n } = params;
    let hifi_factor = derived!(graph, |a_hifi| au(&a_hifi));
    let zeeman_e_factor = derived!(graph, |b_field, g_e| au(&b_field) * au(&g_e));
    let zeeman_n_factor = derived!(graph, |b_field, g_n| au(&b_field) * au(&g_n));

    let hifi = blocks(graph, structure, basis, channels, move |d| d.hifi(atom));
    let zeeman_e = blocks(graph, structure, basis, channels, move |d| d.zeeman_e(atom));
    let zeeman_n = blocks(graph, structure, basis, channels, move |d| d.zeeman_n(atom));

    builder.asymptotic_term(&format!("{prefix}.hifi"), hifi_factor, hifi);
    builder.asymptotic_term(&format!("{prefix}.zeeman_e"), zeeman_e_factor, zeeman_e);
    builder.asymptotic_term(&format!("{prefix}.zeeman_n"), zeeman_n_factor, zeeman_n);
}

impl Problem for DiatomInBFieldProblem {
    type BasisRecipe = DiatomInBFieldBasis;
    type Params = DiatomInBFieldParams;

    const NAME: &str = "diatom in B field";

    const DESCRIPTION: &str = "Atom + Atom in external magnetic field";

    /// Checks that `params` have a potential curve of every total electronic spin of the atoms.
    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        for s_tot in total_spins(&basis_recipe.recipe) {
            ensure!(
                params.pecs.0.contains_key(&SpinConfiguration::Spin(s_tot)),
                "pecs have no curve of total spin {s_tot}"
            );
        }

        Ok(())
    }

    fn build(mut graph: GraphBuilder, inputs: DiatomInputs) -> System<DiatomInputs> {
        let Inputs {
            basis:
                DiatomInBFieldBasisInputs {
                    recipe,
                    projection,
                    l_parity,
                },
            params:
                DiatomInBFieldParamsInputs {
                    b_field,
                    atom_a,
                    atom_b,
                    red_mass,
                    pecs,
                    scalings,
                    spin_orbit,
                },
        } = inputs;

        let structure: Node<Structure> = derived!(graph, no_eq, |recipe| {
            let mut space = FactorSpace::new();
            let diatom = CoupledSIDiatom::push(&mut space, &recipe);

            (Arc::new(space), diatom)
        });
        let basis = derived!(graph, no_eq, |structure, recipe, projection, l_parity| {
            let (space, diatom) = &*structure;
            let homonuclear = recipe.is_homonuclear();

            space.select(
                |x| {
                    (!homonuclear || diatom.allowed_for_identical_atoms(x))
                        && projection.is_none_or(|m| diatom.projection(x) == m)
                        && l_parity.allows(diatom.l(x))
                },
                |x| diatom.l(x),
            )
        });
        let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));
        let red_mass = derived!(graph, |red_mass| au(&red_mass));

        // potential curves of every total spin S, with the projectors on S
        let total_spins = derived!(graph, |recipe| total_spins(&recipe));
        let projectors = derived!(graph, no_eq, |structure, basis, total_spins| {
            let (_, diatom) = &*structure;
            (total_spins.iter())
                .map(|&s_tot| Arc::new(diatom.spin_projector(s_tot).assemble(&basis)))
                .collect::<Vec<_>>()
        });
        let curves = derived!(graph, no_eq, |total_spins, pecs, scalings| {
            (total_spins.iter())
                .map(|&s_tot| {
                    (pecs.scaled_curve(s_tot, &scalings))
                        .expect("the curves of all total spins are checked by Problem::validate")
                })
                .collect::<Vec<_>>()
        });
        let pec_terms = derived!(graph, no_eq, |total_spins, projectors, curves| {
            (total_spins.iter().zip(projectors.iter()).zip(curves.iter()))
                .map(|((s_tot, masking), curve)| RadialTerm {
                    name: s_tot.to_string().into(),
                    masking: Arc::clone(masking),
                    curve: curve.clone(),
                })
                .collect::<Vec<_>>()
        });

        let spin_spin_masking = derived!(graph, no_eq, |structure, basis| {
            let (_, diatom) = &*structure;
            diatom.second_order_so().assemble(&basis)
        });
        let spin_spin = derived!(graph, no_eq, |spin_orbit| spin_spin_curve(Option::as_ref(&spin_orbit)));

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        register_atom(&mut builder, (structure, basis), Atom::A, "atom_a", atom_a, b_field);
        register_atom(&mut builder, (structure, basis), Atom::B, "atom_b", atom_b, b_field);
        builder.radial_terms(pec_terms);
        builder.radial_term("spin_rot_coupling", spin_spin_masking, spin_spin);

        builder.build()
    }

    fn calculations(&self) -> &Calculations<Self> {
        &self.calculations
    }
}

#[cfg(test)]
mod tests {
    use cc_calculations::calculations::dependence::ModifierLookup;
    use serde_json::json;

    use super::*;

    /// Identical atoms with `s = 1/2`, `i = 1`, `l ≤ 2` even, total projection 1, both curves.
    fn inputs() -> (DiatomInBFieldBasis, DiatomInBFieldParams) {
        let basis = json!({
            "atom_a": { "name": "A", "s": 0.5, "i": 1.0 },
            "atom_b": { "name": "A", "s": 0.5, "i": 1.0 },
            "l": { "l_max_projections": 2 },
            "projection": 1.0,
            "l_parity": "even"
        });
        let params = json!({
            "b_field": [100.0, "Gauss"],
            "atom_a": { "a_hifi": [1.0, "GHz"] },
            "atom_b": { "a_hifi": [1.0, "GHz"] },
            "red_mass": [10.0, "u"],
            "pecs": {
                "singlet": { "lenard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                "triplet": { "lenard_jones": { "d_e": [20.0, "cm_inv"], "r_e": [8.5, "bohr"] } }
            }
        });

        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    #[test]
    fn test_validate() {
        let (basis, mut params) = inputs();
        assert!(DiatomInBFieldProblem::validate(&basis, &params).is_ok());

        params.pecs.0.remove(&SpinConfiguration::Triplet);
        let error = DiatomInBFieldProblem::validate(&basis, &params).unwrap_err();
        assert_eq!(error.to_string(), "pecs have no curve of total spin 1");
    }

    #[test]
    fn test_system() {
        let (basis, params) = inputs();
        let mut system = DiatomInBFieldProblem::system(basis, params);

        // even l only
        assert_eq!(system.channels().l(), [0, 2]);
        let names: Vec<Box<str>> = system.radial_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["0".into(), "1".into(), "spin_rot_coupling".into()]);
        assert_eq!(system.asymptotic_terms().len(), 6);

        let l_modifier = diatom_in_b_field_basis_mods::<()>()
            .create("l", json!({ "l_max_projections": 0 }))
            .unwrap();
        l_modifier.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().l(), [0]);
    }
}
