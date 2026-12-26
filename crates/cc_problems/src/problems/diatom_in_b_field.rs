//! `diatom in B field`: two atoms with hyperfine structure in a magnetic field, coupled by
//! potential curves of their total electronic spin and optionally by the spin–spin dipole
//! interaction and the second-order spin–orbit coupling.
//!
//! The states are `|(s_a s_b) S M_S⟩|(i_a i_b) I M_I⟩|l m_l⟩` ([`CoupledSIDiatom`]), optionally of
//! a fixed total projection and parity of `l`, and of the exchange symmetry of identical atoms
//! for a homonuclear recipe; blocked by `l`.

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
};
use atomic_systems::interactions::pec::{
    PecPolarizationScalings,
    PecPolarizations,
};
use atomic_systems::interactions::{
    Interactions,
    SpinConfiguration,
};
use atomic_systems::orbital::{
    OrbitalParity,
    OrbitalRecipe,
};
use cc_calculations::{
    Calculations,
    Inputs,
    ModifierRecipe,
    ModifierRegistry,
    Problem,
    ProblemInputs,
    pec_scaling_recipe,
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
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    MagneticField,
    Mass,
};

use crate::problems::common::{
    ScanProblem,
    Structure,
    au_node,
    register_atom,
    scan_calculations,
    spin_spin_term,
};

/// The basis recipe: the atoms, the orbital angular momenta and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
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
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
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

    /// whether to include the magnetic dipole interaction of the electron spins, `−α²/r³`
    #[serde(default)]
    pub spin_spin: bool,
    /// effective second-order spin–orbit curve, with the same angular part as the spin–spin term
    #[serde(default)]
    pub spin_orbit: Option<Interactions>,
}

type DiatomInputs = ProblemInputs<DiatomInBFieldProblem>;

/// Basis modifier `l` (the orbital recipe); parameter modifiers `magnetic_field`, `pec_scaling` and
/// `red_mass`, all of which bound-state searches may vary; levels over `magnetic_field`.
impl ScanProblem for DiatomInBFieldProblem {
    fn basis_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
        ModifierRegistry::new().with(
            "l",
            ModifierRecipe::update_input(
                |i: &DiatomInputs| i.basis.recipe,
                |recipe: &mut DiatomRecipe, l: &OrbitalRecipe| recipe.l = *l,
            ),
        )
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
        Self::bound_search_mods()
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
        Self::levels_mods()
            .with(
                "pec_scaling",
                pec_scaling_recipe(|i: &DiatomInputs| (i.params.pecs, i.params.scalings)),
            )
            .with("red_mass", ModifierRecipe::set_input(|i: &DiatomInputs| i.params.red_mass))
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
        ModifierRegistry::new().with(
            "magnetic_field",
            ModifierRecipe::set_input(|i: &DiatomInputs| i.params.b_field),
        )
    }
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
        Self {
            calculations: scan_calculations(),
        }
    }
}

/// Returns the total electronic spins of the atoms of `recipe`.
fn total_spins(recipe: &DiatomRecipe) -> Vec<HalfU32> {
    get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s])
        .into_iter()
        .map(|s_tot| s_tot.s())
        .collect()
}

/// Registers the hyperfine and Zeeman terms of `atom`, named `{prefix}.hifi`,
/// `{prefix}.zeeman_e` and `{prefix}.zeeman_n`.
fn register_diatom_atom(
    builder: &mut SystemBuilder<DiatomInputs>,
    nodes: (Node<Structure<CoupledSIDiatom>>, Node<Basis<u32>>),
    atom: Atom,
    prefix: &str,
    params: (AtomParamsInputs, Input<Scalar<MagneticField>>),
) {
    let operators = (
        move |d: &CoupledSIDiatom| d.hifi(atom),
        move |d: &CoupledSIDiatom| d.zeeman_e(atom),
        move |d: &CoupledSIDiatom| d.zeeman_n(atom),
    );

    register_atom(builder, nodes, prefix, params, operators);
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
                    spin_spin,
                    spin_orbit,
                },
        } = inputs;

        let structure: Node<Structure<CoupledSIDiatom>> = derived!(graph, no_eq, |recipe| {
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
        let red_mass = au_node(&mut graph, red_mass);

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

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        register_diatom_atom(&mut builder, (structure, basis), Atom::A, "atom_a", (atom_a, b_field));
        register_diatom_atom(&mut builder, (structure, basis), Atom::B, "atom_b", (atom_b, b_field));
        builder.radial_terms(pec_terms);
        spin_spin_term(
            &mut builder,
            (structure, basis),
            (spin_spin, spin_orbit),
            CoupledSIDiatom::second_order_so,
        );

        builder.build()
    }

    fn calculations(&self) -> &Calculations<Self> {
        &self.calculations
    }
}

#[cfg(test)]
mod tests {
    use cc_calculations::modifier::ModifierLookup;
    use cc_math_utils::assert_approx_eq;
    use coupled_chan::Interaction;
    use serde_json::json;
    use unit_systems::CODATA_2022;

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
        assert_eq!(names, ["0".into(), "1".into()]);
        assert_eq!(system.asymptotic_terms().len(), 6);

        let l_modifier = DiatomInBFieldProblem::basis_mods::<()>()
            .create("l", json!({ "l_max_projections": 0 }))
            .unwrap();
        l_modifier.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().l(), [0]);
    }

    /// The angular part times `−α²/r³`, the second-order spin–orbit curve, or their sum.
    #[test]
    fn test_spin_spin_term() {
        let r = 5.0_f64;
        let spin_orbit = json!({ "analytic": { "power_law": [{ "n": 6, "d": [2.0, "Hartree"], "r_e": [1.0, "bohr"] }] } });
        let spin_orbit: Interactions = serde_json::from_value(spin_orbit).unwrap();
        let dipole = -CODATA_2022.fine_constant.powi(2) / r.powi(3);
        let second_order = spin_orbit.interactions().value(r);

        for (spin_spin, spin_orbit, expected) in [
            (false, None, None),
            (true, None, Some(dipole)),
            (false, Some(&spin_orbit), Some(second_order)),
            (true, Some(&spin_orbit), Some(dipole + second_order)),
        ] {
            let (basis, mut params) = inputs();
            params.spin_spin = spin_spin;
            params.spin_orbit = spin_orbit.cloned();
            let mut system = DiatomInBFieldProblem::system(basis, params);

            let terms = system.radial_terms();
            let term = terms.iter().find(|term| &*term.name == "spin_rot_coupling");
            assert_eq!(term.is_some(), expected.is_some());
            if let (Some(term), Some(expected)) = (term, expected) {
                assert_approx_eq!(term.curve.value(r), expected, 1e-14);
                assert!(term.masking.norm_max() > 0.1);
            }
        }
    }
}
