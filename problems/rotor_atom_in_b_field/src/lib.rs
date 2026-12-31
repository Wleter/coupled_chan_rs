//! `rotor + atom in B field`: a diatomic rotor and an atom with hyperfine structure in a magnetic
//! field, coupled by the Legendre components of potential surfaces of their total electronic spin
//! and by the spin–spin dipole interaction.
//!
//! The states are `|s_r m⟩|s m⟩|i m⟩|i_ra m⟩|i_rb m⟩|(n l) N M_N⟩` ([`RotorAtom`]), optionally of
//! a fixed total projection and parity of `l`; blocked by `l`.

use anyhow::{
    Result,
    ensure,
};
use coupled_chan_rs::atomic_systems::atom::AtomStructure;
use coupled_chan_rs::atomic_systems::atom_operators::{
    AtomParams,
    electron_g_e,
};
use coupled_chan_rs::atomic_systems::diatom::{
    Atom,
    spin_spin_term,
};
use coupled_chan_rs::atomic_systems::interactions::pes::{
    PesPolarizationScalings,
    PesPolarizations,
};
use coupled_chan_rs::atomic_systems::rotor_atom::{
    RotorAtom,
    RotorAtomRecipe,
};
use coupled_chan_rs::atomic_systems::selection::StateSelection;
use coupled_chan_rs::atomic_systems::tram::TotalRotationRecipe;
use coupled_chan_rs::cc_calculations::pes_scaling_recipe;
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::spin_algebra::half_integer::HalfU32;
use coupled_chan_rs::spin_algebra::{
    SpinMagLike,
    get_spin_pair_magnitudes,
};
use serde::{
    Deserialize,
    Serialize,
};

/// The basis recipe: the rotor, the atom, their rotation and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorAtomInBFieldBasis {
    #[serde(flatten)]
    pub recipe: RotorAtomRecipe,
    #[serde(flatten)]
    pub selection: StateSelection,
}

/// The hyperfine and Zeeman parameters of the rotor spins.
#[derive(Debug, Clone, PartialEq, Parameters, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct RotorSpinParams {
    /// isotropic hyperfine constant of the first nucleus, the factor of `s · i_a`
    pub a_hifi_a: Scalar<Energy>,
    /// isotropic hyperfine constant of the second nucleus, the factor of `s · i_b`
    pub a_hifi_b: Scalar<Energy>,
    /// anisotropic hyperfine constant of the first nucleus, the factor of
    /// `(√6/3) [s ⊗ i_a]^(2) · C^(2)` with the direction of the rotor axis in `C^(2)`
    pub c_hifi_a: Scalar<Energy>,
    /// anisotropic hyperfine constant of the second nucleus, the factor of
    /// `(√6/3) [s ⊗ i_b]^(2) · C^(2)` with the direction of the rotor axis in `C^(2)`
    pub c_hifi_b: Scalar<Energy>,

    /// g-factor of the electronic spin, that of the free electron by default; the energy in a field
    /// `B` is `-g_e B m_s`
    pub g_e: Scalar<MagneticDipole>,
    /// g-factor of the first nucleus; the energy in a field `B` is `-g_n_a B m_i_a`
    pub g_n_a: Scalar<MagneticDipole>,
    /// g-factor of the second nucleus; the energy in a field `B` is `-g_n_b B m_i_b`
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
    /// rotational constant, the factor of `n²`
    pub rot_const: Scalar<Energy>,
    /// centrifugal distortion constant, the factor of `-n⁴`
    #[serde(default)]
    pub rot_distortion: Scalar<Energy>,

    /// electron spin–rotation constant, the factor of `s · n`
    #[serde(default)]
    pub spin_e_rot: Scalar<Energy>,

    /// spin–rotation constant of the first nucleus, the factor of `i_a · n`
    #[serde(default)]
    pub spin_n_a_rot: Scalar<Energy>,

    /// spin–rotation constant of the second nucleus, the factor of `i_b · n`
    #[serde(default)]
    pub spin_n_b_rot: Scalar<Energy>,
}

/// The parameters of the Hamiltonian.
#[derive(Debug, Clone, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorAtomInBFieldParams {
    /// magnetic field, set by `magnetic_field` in grids and searches
    #[parameter(scan(levels, bound_search), name = "magnetic_field")]
    #[serde(default)]
    pub b_field: Scalar<MagneticField>,
    /// reduced mass of the rotor and the atom
    #[parameter(scan(bound_search))]
    pub red_mass: Scalar<Mass>,

    /// hyperfine and Zeeman parameters of the rotor
    #[parameter(nested)]
    #[serde(default)]
    pub rotor_spins: RotorSpinParams,

    /// internal structure of the atom
    #[parameter(nested)]
    #[serde(default)]
    pub atom: AtomParams,

    /// rotational and spin–rotation constants of the rotor
    #[parameter(nested)]
    pub rotor: RotorParams,

    /// potential surfaces of the total electronic spins
    pub pes: PesPolarizations,
    /// scalings of the potential surfaces
    #[serde(default)]
    pub scalings: PesPolarizationScalings,

    /// whether to include the magnetic dipole interaction of the electron spins, `−α²/r³`
    #[serde(default)]
    pub spin_spin: bool,
    /// effective second-order spin–orbit curve, with the same angular part as the spin–spin term
    #[serde(default)]
    pub spin_orbit: Option<Interactions>,
}

type RotorAtomInputs = ProblemInputs<RotorAtomInBFieldProblem>;

/// A diatomic rotor and an atom in a magnetic field.
///
/// Basis modifiers `n_max`, `l_max` and `n_tot` (the largest `N`, keeping the kind of
/// [`TotalRotationRecipe`]); parameter modifiers `magnetic_field`, `pes_scaling` and `red_mass`,
/// all of which bound-state searches may vary; levels over `magnetic_field`.
pub struct RotorAtomInBFieldProblem;

/// Returns the total electronic spins of the rotor and the atom of `recipe`.
fn total_spins(recipe: &RotorAtomRecipe) -> Vec<HalfU32> {
    get_spin_pair_magnitudes([recipe.rotor.s], [recipe.atom.s])
        .into_iter()
        .map(|s_tot| s_tot.s())
        .collect()
}

/// Returns the recipe of the modifier `pes_scaling`, which scales the potential surfaces.
fn pes_scaling<C: 'static>() -> ModifierRecipe<RotorAtomInputs, C> {
    pes_scaling_recipe(|i: &RotorAtomInputs| (i.params.pes, i.params.scalings))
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
            basis: RotorAtomInBFieldBasisInputs { recipe, selection },
            params:
                RotorAtomInBFieldParamsInputs {
                    b_field,
                    red_mass,
                    rotor_spins: s,
                    atom,
                    rotor: r,
                    pes,
                    scalings,
                    spin_spin,
                    spin_orbit,
                },
        } = inputs;

        let structure = structure_node(&mut graph, recipe, RotorAtom::push);
        let basis = derived!(graph, no_eq, |structure, selection| {
            let (space, rotor_atom) = &*structure;

            space.select(
                |x| selection.allows(rotor_atom.projection(x), rotor_atom.l(x)),
                |x| rotor_atom.l(x),
            )
        });

        // Legendre components λ of the surfaces of every total spin S
        let components = derived!(graph, |recipe, pes| {
            (total_spins(&recipe).into_iter())
                .flat_map(|s_tot| {
                    let lambdas =
                        (pes.components(s_tot)).expect("the surfaces of all total spins are checked by Problem::validate");
                    lambdas.into_iter().map(move |lambda| (s_tot, lambda))
                })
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

        let mut b = HamiltonianBuilder::new(graph, inputs, structure, basis, red_mass);
        b.asymptotic_term("atom.hifi", atom.a_hifi, |ra| ra.atom.hifi());
        b.asymptotic_term("atom.zeeman_e", (b_field, atom.g_e), |ra| ra.atom.zeeman_e());
        b.asymptotic_term("atom.zeeman_n", (b_field, atom.g_n), |ra| ra.atom.zeeman_n());

        b.asymptotic_term("rotor_energy", r.rot_const, RotorAtom::rot_energy);
        b.asymptotic_term("rotor_energy_distortion", r.rot_distortion, RotorAtom::rot_energy_distortion);
        b.asymptotic_term("rotor.hifi_a", s.a_hifi_a, |ra| ra.rotor.hifi(Atom::A));
        b.asymptotic_term("rotor.hifi_b", s.a_hifi_b, |ra| ra.rotor.hifi(Atom::B));
        b.asymptotic_term("rotor.zeeman_e", (b_field, s.g_e), |ra| ra.rotor.zeeman_e());
        b.asymptotic_term("rotor.zeeman_n_a", (b_field, s.g_n_a), |ra| ra.rotor.zeeman_n(Atom::A));
        b.asymptotic_term("rotor.zeeman_n_b", (b_field, s.g_n_b), |ra| ra.rotor.zeeman_n(Atom::B));
        b.asymptotic_term("rotor.aniso_hifi_a", s.c_hifi_a, |ra| ra.aniso_hifi(Atom::A));
        b.asymptotic_term("rotor.aniso_hifi_b", s.c_hifi_b, |ra| ra.aniso_hifi(Atom::B));
        b.asymptotic_term("rotor.e_rot", r.spin_e_rot, RotorAtom::spin_e_rot);
        b.asymptotic_term("rotor.n_a_rot", r.spin_n_a_rot, |ra| ra.spin_n_rot(Atom::A));
        b.asymptotic_term("rotor.n_b_rot", r.spin_n_b_rot, |ra| ra.spin_n_rot(Atom::B));

        b.radial_family(
            components,
            |(s_tot, lambda)| format!("pes_s_{s_tot}_lambda_{lambda}"),
            curves,
            |ra, &(s_tot, lambda)| ra.pes_legendre_component(lambda, s_tot),
        );
        spin_spin_term(&mut b, (spin_spin, spin_orbit), RotorAtom::second_order_so);

        b.build()
    }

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
        RotorAtomInBFieldParams::scan_mods(ScanKind::Grid, |i: &RotorAtomInputs| i.params).with("pes_scaling", pes_scaling())
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<RotorAtomInputs, C> {
        RotorAtomInBFieldParams::scan_mods(ScanKind::BoundSearch, |i: &RotorAtomInputs| i.params)
            .with("pes_scaling", pes_scaling())
    }
}

#[cfg(test)]
mod tests {
    use coupled_chan_rs::atomic_systems::interactions::SpinConfiguration;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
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
                "0": { "lennard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                "2": { "lennard_jones": { "d_e": [10.0, "cm_inv"], "r_e": [7.0, "bohr"] } }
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
        let expected = ["pes_s_0_lambda_0", "pes_s_0_lambda_2", "pes_s_1_lambda_0", "pes_s_1_lambda_2"];
        assert_eq!(names, expected.map(Box::<str>::from));
        assert_eq!(system.asymptotic_terms().len(), 15);

        let l_max = RotorAtomInBFieldProblem::basis_mods::<()>()
            .create("l_max", json!(1))
            .unwrap();
        l_max.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().l(), [0, 1]);
    }
}
