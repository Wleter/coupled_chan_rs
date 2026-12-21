//! `rotor + atom in B field`: a diatomic rotor and an atom with hyperfine structure in a magnetic
//! field, coupled by the Legendre components of potential surfaces of their total electronic spin
//! and by the spin–spin dipole interaction.
//!
//! The states are `|s_r m⟩|s m⟩|i m⟩|i_ra m⟩|i_rb m⟩|(n l) N M_N⟩` ([`RotorAtom`]), optionally of
//! a fixed total projection and parity of `l`; blocked by `l`.

use std::sync::Arc;

use anyhow::{
    Result,
    ensure,
};
use atomic_systems::atom::AtomStructure;
use atomic_systems::atom_operators::{
    AtomParams,
    electron_g_e,
};
use atomic_systems::diatom::{
    Atom,
    spin_spin_curve,
};
use atomic_systems::interactions::Interactions;
use atomic_systems::interactions::pes::{
    PesPolarizationScalings,
    PesPolarizations,
};
use atomic_systems::orbital::OrbitalParity;
use atomic_systems::rotor_atom::{
    RotorAtom,
    RotorAtomRecipe,
};
use atomic_systems::tram::TotalRotationRecipe;
use cc_calculations::{
    Calculations,
    Inputs,
    ModifierRecipe,
    ModifierRegistry,
    Problem,
    ProblemInputs,
    pes_scaling_recipe,
};
use cc_system::{
    Channels,
    GraphBuilder,
    Input,
    Node,
    Parameters,
    RadialTerm,
    System,
    SystemBuilder,
    derived,
};
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorSpace,
};
use serde::{
    Deserialize,
    Serialize,
};
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::{
    SpinMagLike,
    get_spin_pair_magnitudes,
};
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    MagneticDipole,
    MagneticField,
    Mass,
};

use crate::problems::common::{
    ScanProblem,
    Structure,
    au_node,
    operator_term,
    register_atom,
    scan_calculations,
    zeeman_node,
};

/// The basis recipe: the rotor, the atom, their rotation and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorAtomInBFieldBasis {
    #[serde(flatten)]
    pub recipe: RotorAtomRecipe,
    /// total projection of the selected states, all if absent
    #[serde(default)]
    #[schemars(with = "Option<atomic_systems::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
    /// parity of `l` of the selected states
    #[serde(default)]
    pub l_parity: OrbitalParity,
}

/// The hyperfine and Zeeman parameters of the rotor spins.
#[derive(Debug, Clone, PartialEq, Parameters, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct RotorSpinParams {
    pub a_hifi_a: Scalar<Energy>,
    pub a_hifi_b: Scalar<Energy>,
    pub c_hifi_a: Scalar<Energy>,
    pub c_hifi_b: Scalar<Energy>,

    pub g_e: Scalar<MagneticDipole>,
    pub g_n_a: Scalar<MagneticDipole>,
    pub g_n_b: Scalar<MagneticDipole>,
}

impl Default for RotorSpinParams {
    fn default() -> Self {
        Self {
            a_hifi_a: Default::default(),
            a_hifi_b: Default::default(),
            c_hifi_a: Default::default(),
            c_hifi_b: Default::default(),
            g_e: electron_g_e(),
            g_n_a: Default::default(),
            g_n_b: Default::default(),
        }
    }
}

/// The rotational and spin–rotation constants of the rotor.
#[derive(Debug, Clone, PartialEq, Parameters, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorParams {
    pub rot_const: Scalar<Energy>,
    #[serde(default)]
    pub rot_distortion: Scalar<Energy>,

    #[serde(default)]
    pub spin_e_rot: Scalar<Energy>,

    #[serde(default)]
    pub spin_n_a_rot: Scalar<Energy>,

    #[serde(default)]
    pub spin_n_b_rot: Scalar<Energy>,
}

/// The parameters of the Hamiltonian.
#[derive(Debug, Clone, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorAtomInBFieldParams {
    #[serde(default)]
    pub b_field: Scalar<MagneticField>,
    pub red_mass: Scalar<Mass>,

    #[parameter(nested)]
    #[serde(default)]
    pub rotor_spins: RotorSpinParams,

    #[parameter(nested)]
    #[serde(default)]
    pub atom: AtomParams,

    #[parameter(nested)]
    pub rotor: RotorParams,

    /// potential surfaces of the total electronic spins
    pub pes: PesPolarizations,
    #[serde(default)]
    pub scalings: PesPolarizationScalings,

    /// effective second-order spin–orbit curve, added to the spin–spin dipole term
    #[serde(default)]
    pub spin_orbit: Option<Interactions>,
}

type RotorAtomInputs = ProblemInputs<RotorAtomInBFieldProblem>;

/// Basis modifiers `n_max`, `l_max` and `n_tot` (the largest `N`, keeping the kind of
/// [`TotalRotationRecipe`]); parameter modifiers `magnetic_field`, `pes_scaling` and `red_mass`,
/// all of which bound-state searches may vary; levels over `magnetic_field`.
impl ScanProblem for RotorAtomInBFieldProblem {
    fn basis_mods<C: 'static>() -> ModifierRegistry<RotorAtomInputs, C> {
        let recipe = |i: &RotorAtomInputs| i.basis.recipe;

        ModifierRegistry::new()
            .with(
                "n_max",
                ModifierRecipe::update_input(recipe, |r: &mut RotorAtomRecipe, n: &u32| r.tram.n_max = *n),
            )
            .with(
                "l_max",
                ModifierRecipe::update_input(recipe, |r: &mut RotorAtomRecipe, l: &u32| r.tram.l_max = Some(*l)),
            )
            .with(
                "n_tot",
                ModifierRecipe::update_input(recipe, |r: &mut RotorAtomRecipe, n: &u32| match &mut r.tram.n_tot {
                    TotalRotationRecipe::Single(n_tot)
                    | TotalRotationRecipe::SingleWithProjection(n_tot, _)
                    | TotalRotationRecipe::SingleWithProjections(n_tot)
                    | TotalRotationRecipe::UpTo(n_tot)
                    | TotalRotationRecipe::UpToAllProjections(n_tot) => *n_tot = *n,
                }),
            )
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<RotorAtomInputs, C> {
        Self::bound_search_mods()
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<RotorAtomInputs, C> {
        Self::levels_mods()
            .with(
                "pes_scaling",
                pes_scaling_recipe(|i: &RotorAtomInputs| (i.params.pes, i.params.scalings)),
            )
            .with("red_mass", ModifierRecipe::set_input(|i: &RotorAtomInputs| i.params.red_mass))
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<RotorAtomInputs, C> {
        ModifierRegistry::new().with(
            "magnetic_field",
            ModifierRecipe::set_input(|i: &RotorAtomInputs| i.params.b_field),
        )
    }
}

pub struct RotorAtomInBFieldProblem {
    calculations: Calculations<Self>,
}

impl Default for RotorAtomInBFieldProblem {
    fn default() -> Self {
        Self::new()
    }
}

impl RotorAtomInBFieldProblem {
    pub fn new() -> Self {
        Self {
            calculations: scan_calculations(),
        }
    }
}

/// Returns the total electronic spins of the rotor and the atom of `recipe`.
fn total_spins(recipe: &RotorAtomRecipe) -> Vec<HalfU32> {
    get_spin_pair_magnitudes([recipe.rotor.s], [recipe.atom.s])
        .into_iter()
        .map(|s_tot| s_tot.s())
        .collect()
}

type Nodes = (Node<Structure<RotorAtom>>, Node<Basis<u32>>);

/// Registers the term `name` of the coupling constant `constant` and the operator `operator`.
fn constant_term(
    builder: &mut SystemBuilder<RotorAtomInputs>,
    nodes: Nodes,
    name: &str,
    constant: Input<Scalar<Energy>>,
    operator: impl Fn(&RotorAtom) -> FactorOperator + Send + Sync + 'static,
) {
    let factor = au_node(builder.graph(), constant);
    operator_term(builder, name, factor, nodes, operator);
}

/// Registers the Zeeman term `name` of the g-factor `g` and the operator `operator`.
fn zeeman_term(
    builder: &mut SystemBuilder<RotorAtomInputs>,
    nodes: Nodes,
    name: &str,
    (b_field, g): (Input<Scalar<MagneticField>>, Input<Scalar<MagneticDipole>>),
    operator: impl Fn(&RotorAtom) -> FactorOperator + Send + Sync + 'static,
) {
    let factor = zeeman_node(builder.graph(), b_field, g);
    operator_term(builder, name, factor, nodes, operator);
}

impl Problem for RotorAtomInBFieldProblem {
    type BasisRecipe = RotorAtomInBFieldBasis;
    type Params = RotorAtomInBFieldParams;

    const NAME: &str = "rotor + atom in B field";

    const DESCRIPTION: &str = "Rotor + Atom in external magnetic field";

    /// Checks that `params` have a potential surface of every total electronic spin of the rotor
    /// and the atom.
    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        for s_tot in total_spins(&basis_recipe.recipe) {
            ensure!(
                params.pes.components(s_tot).is_some(),
                "pes have no surface of total spin {s_tot}"
            );
        }

        Ok(())
    }

    fn build(mut graph: GraphBuilder, inputs: RotorAtomInputs) -> System<RotorAtomInputs> {
        let Inputs {
            basis:
                RotorAtomInBFieldBasisInputs {
                    recipe,
                    projection,
                    l_parity,
                },
            params:
                RotorAtomInBFieldParamsInputs {
                    b_field,
                    red_mass,
                    rotor_spins: s,
                    atom,
                    rotor: r,
                    pes,
                    scalings,
                    spin_orbit,
                },
        } = inputs;

        let structure: Node<Structure<RotorAtom>> = derived!(graph, no_eq, |recipe| {
            let mut space = FactorSpace::new();
            let rotor_atom = RotorAtom::push(&mut space, &recipe);

            (Arc::new(space), rotor_atom)
        });
        let basis = derived!(graph, no_eq, |structure, projection, l_parity| {
            let (space, rotor_atom) = &*structure;

            space.select(
                |x| projection.is_none_or(|m| rotor_atom.projection(x) == m) && l_parity.allows(rotor_atom.l(x)),
                |x| rotor_atom.l(x),
            )
        });
        let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));
        let red_mass = au_node(&mut graph, red_mass);

        // Legendre components λ of the surfaces of every total spin S, with their angular parts
        let components = derived!(graph, |recipe, pes| {
            (total_spins(&recipe).into_iter())
                .flat_map(|s_tot| {
                    let lambdas =
                        (pes.components(s_tot)).expect("the surfaces of all total spins are checked by Problem::validate");
                    lambdas.into_iter().map(move |lambda| (s_tot, lambda))
                })
                .collect::<Vec<_>>()
        });
        let maskings = derived!(graph, no_eq, |structure, basis, components| {
            let (_, rotor_atom) = &*structure;
            (components.iter())
                .map(|&(s_tot, lambda)| Arc::new(rotor_atom.pes_legendre_component(lambda, s_tot).assemble(&basis)))
                .collect::<Vec<_>>()
        });
        let curves = derived!(graph, no_eq, |components, pes, scalings| {
            (components.iter())
                .map(|&(s_tot, lambda)| {
                    (pes.scaled_component(s_tot, lambda, &scalings))
                        .expect("the surfaces of all total spins are checked by Problem::validate")
                })
                .collect::<Vec<_>>()
        });
        let pes_terms = derived!(graph, no_eq, |components, maskings, curves| {
            (components.iter().zip(maskings.iter()).zip(curves.iter()))
                .map(|(((s_tot, lambda), masking), curve)| RadialTerm {
                    name: format!("pes_s_{s_tot}_lambda_{lambda}").into(),
                    masking: Arc::clone(masking),
                    curve: curve.clone(),
                })
                .collect::<Vec<_>>()
        });

        let spin_spin_masking = derived!(graph, no_eq, |structure, basis| {
            let (_, rotor_atom) = &*structure;
            rotor_atom.second_order_so().assemble(&basis)
        });
        let spin_spin = derived!(graph, no_eq, |spin_orbit| spin_spin_curve(Option::as_ref(&spin_orbit)));

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        let nodes = (structure, basis);
        let atom_operators = (
            |ra: &RotorAtom| ra.atom.hifi(),
            |ra: &RotorAtom| ra.atom.zeeman_e(),
            |ra: &RotorAtom| ra.atom.zeeman_n(),
        );
        register_atom(&mut builder, nodes, "atom", (atom, b_field), atom_operators);

        let b = &mut builder;
        constant_term(b, nodes, "rotor_energy", r.rot_const, RotorAtom::rot_energy);
        constant_term(
            b,
            nodes,
            "rotor_energy_distortion",
            r.rot_distortion,
            RotorAtom::rot_energy_distortion,
        );
        constant_term(b, nodes, "rotor.hifi_a", s.a_hifi_a, |ra| ra.rotor.hifi(Atom::A));
        constant_term(b, nodes, "rotor.hifi_b", s.a_hifi_b, |ra| ra.rotor.hifi(Atom::B));
        zeeman_term(b, nodes, "rotor.zeeman_e", (b_field, s.g_e), |ra| ra.rotor.zeeman_e());
        zeeman_term(b, nodes, "rotor.zeeman_n_a", (b_field, s.g_n_a), |ra| {
            ra.rotor.zeeman_n(Atom::A)
        });
        zeeman_term(b, nodes, "rotor.zeeman_n_b", (b_field, s.g_n_b), |ra| {
            ra.rotor.zeeman_n(Atom::B)
        });
        constant_term(b, nodes, "rotor.aniso_hifi_a", s.c_hifi_a, |ra| ra.aniso_hifi(Atom::A));
        constant_term(b, nodes, "rotor.aniso_hifi_b", s.c_hifi_b, |ra| ra.aniso_hifi(Atom::B));
        constant_term(b, nodes, "rotor.e_rot", r.spin_e_rot, RotorAtom::spin_e_rot);
        constant_term(b, nodes, "rotor.n_a_rot", r.spin_n_a_rot, |ra| ra.spin_n_rot(Atom::A));
        constant_term(b, nodes, "rotor.n_b_rot", r.spin_n_b_rot, |ra| ra.spin_n_rot(Atom::B));

        builder.radial_terms(pes_terms);
        builder.radial_term("spin_rot_coupling", spin_spin_masking, spin_spin);

        builder.build()
    }

    fn calculations(&self) -> &Calculations<Self> {
        &self.calculations
    }
}

#[cfg(test)]
mod tests {
    use atomic_systems::interactions::SpinConfiguration;
    use cc_calculations::modifier::ModifierLookup;
    use serde_json::json;

    use super::*;

    /// A rotor with `s = 1/2`, `i_b = 1/2` and an atom with `s = 1/2`, `i = 1/2`; `n ≤ 1`,
    /// `N ≤ 1` with all projections, total projection 1, both surfaces with `λ = 0, 2`.
    fn inputs() -> (RotorAtomInBFieldBasis, RotorAtomInBFieldParams) {
        let basis = json!({
            "rotor": { "name": "R", "s": 0.5, "i_a": 0.0, "i_b": 0.5 },
            "atom": { "name": "A", "s": 0.5, "i": 0.5 },
            "tram": { "n_max": 1, "n_tot": { "up_to_all_projections": 1 }, "parity": "all" },
            "projection": 1.0
        });
        let surface = json!({
            "legendre_components": {
                "0": { "lenard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                "2": { "lenard_jones": { "d_e": [10.0, "cm_inv"], "r_e": [7.0, "bohr"] } }
            }
        });
        let params = json!({
            "b_field": [100.0, "Gauss"],
            "red_mass": [10.0, "u"],
            "atom": { "a_hifi": [1.0, "GHz"] },
            "rotor": { "rot_const": [10.0, "GHz"] },
            "pes": { "singlet": surface, "triplet": surface }
        });

        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    #[test]
    fn test_validate() {
        let (basis, mut params) = inputs();
        assert!(RotorAtomInBFieldProblem::validate(&basis, &params).is_ok());

        params.pes.0.remove(&SpinConfiguration::Singlet);
        let error = RotorAtomInBFieldProblem::validate(&basis, &params).unwrap_err();
        assert_eq!(error.to_string(), "pes have no surface of total spin 0");
    }

    #[test]
    fn test_system() {
        let (basis, params) = inputs();
        let mut system = RotorAtomInBFieldProblem::system(basis, params);

        // l ≤ n_max + N_max
        assert_eq!(system.channels().l(), [0, 1, 2]);
        let names: Vec<Box<str>> = system.radial_terms().iter().map(|term| term.name.clone()).collect();
        let expected = [
            "pes_s_0_lambda_0",
            "pes_s_0_lambda_2",
            "pes_s_1_lambda_0",
            "pes_s_1_lambda_2",
            "spin_rot_coupling",
        ];
        assert_eq!(names, expected.map(Box::<str>::from));
        assert_eq!(system.asymptotic_terms().len(), 15);

        let l_max = RotorAtomInBFieldProblem::basis_mods::<()>()
            .create("l_max", json!(1))
            .unwrap();
        l_max.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().l(), [0, 1]);
    }
}
