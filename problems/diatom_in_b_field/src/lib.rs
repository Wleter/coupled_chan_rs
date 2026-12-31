//! `diatom in B field`: two atoms with hyperfine structure in a magnetic field, coupled by
//! potential curves of their total electronic spin and optionally by the spin–spin dipole
//! interaction and the second-order spin–orbit coupling.
//!
//! The states are `|(s_a s_b) S M_S⟩|(i_a i_b) I M_I⟩|l m_l⟩` ([`CoupledSIDiatom`]), optionally of
//! a fixed total projection and parity of `l`, and of the exchange symmetry of identical atoms
//! for a homonuclear recipe; blocked by `l`. The channels are named by `l`, `m_l` and the states of
//! the atoms, `f_a`, `m_f_a`, `f_b`, `m_f_b` ([`named_channels`]).

use anyhow::{
    Result,
    ensure,
};
use coupled_chan_rs::atomic_systems::atom::{
    atom_eigenstates_node,
    atom_products,
};
use coupled_chan_rs::atomic_systems::atom_operators::{
    AtomParams,
    AtomParamsInputs,
};
use coupled_chan_rs::atomic_systems::diatom::{
    Atom,
    CoupledSIDiatom,
    DiatomRecipe,
    DiatomStructure,
    spin_spin_term,
};
use coupled_chan_rs::atomic_systems::interactions::SpinConfiguration;
use coupled_chan_rs::atomic_systems::interactions::pec::{
    PecPolarizationScalings,
    PecPolarizations,
};
use coupled_chan_rs::atomic_systems::orbital::OrbitalRecipe;
use coupled_chan_rs::atomic_systems::selection::StateSelection;
use coupled_chan_rs::cc_calculations::pec_scaling_recipe;
use coupled_chan_rs::cc_system::{
    Input,
    NameFields,
    QuantumNumber,
    named_channels,
};
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::spin_algebra::half_integer::HalfU32;
use coupled_chan_rs::spin_algebra::{
    SpinMagLike,
    get_spin_pair_magnitudes,
};
use serde::Deserialize;

/// The basis recipe: the atoms, the orbital angular momenta and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DiatomInBFieldBasis {
    #[serde(flatten)]
    pub recipe: DiatomRecipe,
    #[serde(flatten)]
    pub selection: StateSelection,
}

/// The parameters of the Hamiltonian.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct DiatomInBFieldParams {
    /// magnetic field, set by `magnetic_field` in grids and searches
    #[parameter(scan(levels, bound_search), name = "magnetic_field")]
    #[serde(default)]
    pub b_field: Scalar<MagneticField>,
    /// internal structure of the first atom
    #[parameter(nested)]
    #[serde(default)]
    pub atom_a: AtomParams,
    /// internal structure of the second atom
    #[parameter(nested)]
    #[serde(default)]
    pub atom_b: AtomParams,

    /// reduced mass of the atoms
    #[parameter(scan(bound_search))]
    pub red_mass: Scalar<Mass>,

    /// potential curves of the total electronic spins
    pub pecs: PecPolarizations,
    /// scalings of the potential curves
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

/// Two atoms in a magnetic field.
///
/// Basis modifier `l` (the orbital recipe); parameter modifiers `magnetic_field`, `pec_scaling` and
/// `red_mass`, all of which bound-state searches may vary; levels over `magnetic_field`.
pub struct DiatomInBFieldProblem;

/// Returns the total electronic spins of the atoms of `recipe`.
fn total_spins(recipe: &DiatomRecipe) -> Vec<HalfU32> {
    get_spin_pair_magnitudes([recipe.atom_a.s], [recipe.atom_b.s])
        .into_iter()
        .map(|s_tot| s_tot.s())
        .collect()
}

/// Registers the hyperfine and Zeeman terms of `atom`, named `{prefix}.hifi`,
/// `{prefix}.zeeman_e` and `{prefix}.zeeman_n`.
fn register_atom(
    builder: &mut HamiltonianBuilder<DiatomInputs, CoupledSIDiatom>,
    atom: Atom,
    prefix: &str,
    params: AtomParamsInputs,
    b_field: Input<Scalar<MagneticField>>,
) {
    let AtomParamsInputs { a_hifi, g_e, g_n } = params;

    builder.asymptotic_term(&format!("{prefix}.hifi"), a_hifi, move |d| d.hifi(atom));
    builder.asymptotic_term(&format!("{prefix}.zeeman_e"), (b_field, g_e), move |d| d.zeeman_e(atom));
    builder.asymptotic_term(&format!("{prefix}.zeeman_n"), (b_field, g_n), move |d| d.zeeman_n(atom));
}

/// Returns the recipe of the modifier `pec_scaling`, which scales the potential curves.
fn pec_scaling<C: 'static>() -> ModifierRecipe<DiatomInputs, C> {
    pec_scaling_recipe(|i: &DiatomInputs| (i.params.pecs, i.params.scalings))
}

/// Returns the fields of the names of the channels: `l`, `m_l` and `f`, `m_f` of each atom.
fn channel_fields() -> NameFields {
    NameFields {
        relative: ["l", "m_l"].map(Into::into).to_vec(),
        labels: [["f_a", "m_f_a"], ["f_b", "m_f_b"]].map(|x| x.map(Into::into).to_vec()),
        levels: ["level_a".into(), "level_b".into()],
    }
}

impl Problem for DiatomInBFieldProblem {
    type BasisRecipe = DiatomInBFieldBasis;
    type Params = DiatomInBFieldParams;

    const NAME: &str = "diatom in B field";

    const DESCRIPTION: &str = "Atom + Atom in external magnetic field";

    /// Checks that `params` have a potential curve of every total electronic spin of the atoms, and
    /// equal parameters of identical atoms.
    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        for s_tot in total_spins(&basis_recipe.recipe) {
            ensure!(
                params.pecs.0.contains_key(&SpinConfiguration::Spin(s_tot)),
                "pecs have no curve of total spin {s_tot}"
            );
        }
        ensure!(
            !basis_recipe.recipe.is_homonuclear() || params.atom_a == params.atom_b,
            "atom_a and atom_b are identical in the basis recipe, but have different parameters"
        );

        Ok(())
    }

    fn build(mut graph: GraphBuilder, inputs: DiatomInputs) -> System<DiatomInputs> {
        let Inputs {
            basis: DiatomInBFieldBasisInputs { recipe, selection },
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

        let structure = structure_node(&mut graph, recipe, CoupledSIDiatom::push);
        let basis = derived!(graph, no_eq, |structure, recipe, selection| {
            let (space, diatom) = &*structure;
            let homonuclear = recipe.is_homonuclear();

            space.select(
                |x| {
                    (!homonuclear || diatom.allowed_for_identical_atoms(x))
                        && selection.allows(diatom.projection(x), diatom.l(x))
                },
                |x| diatom.l(x),
            )
        });

        // potential curves of every total spin S
        let total_spins = derived!(graph, |recipe| total_spins(&recipe));
        let curves = derived!(graph, no_eq, |total_spins, pecs, scalings| {
            (total_spins.iter())
                .map(|&s_tot| {
                    (pecs.scaled_curve(s_tot, &scalings))
                        .expect("the curves of all total spins are checked by Problem::validate")
                })
                .collect::<Vec<_>>()
        });

        let mut builder = HamiltonianBuilder::new(graph, inputs, structure, basis, red_mass);
        register_atom(&mut builder, Atom::A, "atom_a", atom_a, b_field);
        register_atom(&mut builder, Atom::B, "atom_b", atom_b, b_field);
        builder.radial_family(
            total_spins,
            |s_tot| s_tot.to_string(),
            curves,
            |d, &s_tot| d.spin_projector(s_tot),
        );
        let anisotropic = spin_spin_term(&mut builder, (spin_spin, spin_orbit), CoupledSIDiatom::second_order_so);

        // channels, step 1: the eigenstates of each separated atom in |m_s m_i⟩, named by f, m_f
        let graph = builder.graph();
        let recipe_a = derived!(graph, |recipe| recipe.atom_a.clone());
        let recipe_b = derived!(graph, |recipe| recipe.atom_b.clone());
        let states_a = atom_eigenstates_node(graph, recipe_a, atom_a, b_field);
        let states_b = atom_eigenstates_node(graph, recipe_b, atom_b, b_field);

        // step 2: the transformation from |m_sa m_ia m_sb m_ib⟩ to the basis, for all fields
        let transformation = derived!(graph, no_eq, |structure, basis, recipe_a, recipe_b| {
            let (_, diatom) = &*structure;

            diatom.transformation(&basis, [&atom_products(&recipe_a), &atom_products(&recipe_b)])
        });

        // step 3: the products of the states of both atoms, transformed to the basis, for every l,
        // m_l. Without anisotropic terms `l` is conserved and `|l 0⟩` stands for all its
        // projections
        let one_m_l = derived!(graph, |recipe, anisotropic| {
            !*anisotropic && !matches!(recipe.l, OrbitalRecipe::LMaxProjections(_))
        });
        let channel_states = derived!(graph, no_eq, |structure,
                                                     basis,
                                                     recipe,
                                                     states_a,
                                                     states_b,
                                                     transformation,
                                                     one_m_l| {
            let (_, diatom) = &*structure;

            Some(named_channels(
                &basis,
                |x| {
                    let l = diatom.l(x);
                    let degeneracy = if *one_m_l { 2 * l + 1 } else { 1 };
                    (vec![QuantumNumber::from(l as i32), x[diatom.l].m], degeneracy)
                },
                &transformation,
                [&states_a.names, &states_b.names],
                [&states_a.vectors, &states_b.vectors],
                recipe.is_homonuclear(),
                channel_fields(),
            ))
        });
        builder.system().channel_states(channel_states);

        builder.build()
    }

    fn channel_fields() -> Option<NameFields> {
        Some(channel_fields())
    }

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
        DiatomInBFieldParams::scan_mods(ScanKind::Grid, |i: &DiatomInputs| i.params).with("pec_scaling", pec_scaling())
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<DiatomInputs, C> {
        DiatomInBFieldParams::scan_mods(ScanKind::BoundSearch, |i: &DiatomInputs| i.params)
            .with("pec_scaling", pec_scaling())
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan_rs::cc_calculations::Entrance;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::cc_system::au;
    use coupled_chan_rs::coupled_chan::Interaction;
    use coupled_chan_rs::unit_systems::CODATA_2022;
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
                "singlet": { "lennard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                "triplet": { "lennard_jones": { "d_e": [20.0, "cm_inv"], "r_e": [8.5, "bohr"] } }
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

        let (basis, mut params) = inputs();
        params.atom_b = AtomParams::default();
        let error = DiatomInBFieldProblem::validate(&basis, &params).unwrap_err();
        assert!(error.to_string().contains("different parameters"));
    }

    /// `2l + 1` only with `m_l = 0` alone and without the spin–spin and the spin–orbit terms.
    #[test]
    fn test_degeneracy() {
        let spin_orbit = json!({ "analytic": { "power_law": [{ "n": 6, "d": [1.0, "Hartree"], "r_e": [1.0, "bohr"] }] } });
        let spin_orbit: Interactions = serde_json::from_value(spin_orbit).unwrap();

        for (l, spin_spin, spin_orbit, expected) in [
            (OrbitalRecipe::LMax(2), false, None, 5),
            (OrbitalRecipe::Single(2), false, None, 5),
            (OrbitalRecipe::LMaxProjections(2), false, None, 1),
            (OrbitalRecipe::LMax(2), true, None, 1),
            (OrbitalRecipe::LMax(2), false, Some(spin_orbit), 1),
        ] {
            let (mut basis, mut params) = inputs();
            basis.recipe.l = l;
            params.spin_spin = spin_spin;
            params.spin_orbit = spin_orbit;

            let states = DiatomInBFieldProblem::system(basis, params).asymptotic_states();
            let names = states.names.as_ref().expect("diatom channels have names").names();
            for name in names {
                let l = name.relative[0].value();
                assert_eq!(name.degeneracy, if l == 0.0 { 1 } else { expected }, "{name:?}");
            }
        }
    }

    /// The name `(3/2, 1/2) + (1/2, 1/2)` gives the channel of these states in weak and strong
    /// fields.
    #[test]
    fn test_named_entrance() {
        let (basis, params) = inputs();
        let mut system = DiatomInBFieldProblem::system(basis, params);
        let b_field = system.inputs().params.b_field;
        let entrance = json!({ "type": "labels", "f_a": 1.5, "m_f_a": 0.5, "f_b": 0.5, "m_f_b": 0.5 });
        let entrance: Entrance = serde_json::from_value(entrance).unwrap();

        // the two states with m_f = 1/2 of an atom have the sum of energies -A/2 for g_n = 0
        let a_hifi = au(&serde_json::from_value::<Scalar<Energy>>(json!([1.0, "GHz"])).unwrap());
        for field in [0.0, 1.0, 100.0, 5000.0] {
            system.set(b_field, serde_json::from_value(json!([field, "Gauss"])).unwrap());
            let states = system.asymptotic_states();
            let index = entrance.index(&states).unwrap();

            assert_approx_eq!(states.eigenstates.levels.asymptote[index], -a_hifi / 2.0, 1e-12, "{field} G");
        }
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
