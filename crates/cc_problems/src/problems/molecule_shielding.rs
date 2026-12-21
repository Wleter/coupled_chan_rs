//! `molecule shielding`: two identical polar molecules in a static electric field, coupled by
//! the dipole–dipole interaction of their dipole moments along the molecular axes (Mukherjee,
//! Frye, Hutson, Phys. Rev. Research 5, 023102 (2023)).
//!
//! Each molecule is a rigid rotor with rotational constant `B` and dipole moment `μ` in the field
//! `F` along `z`, with the Hamiltonian `B n² − μ F cos θ`. Its rotational states `n ≤ n_max` are
//! dressed by the field to the eigenstates `|ñ m_n⟩` ([`RotorRotation::dressing`]), of which those
//! with `ñ ≤ ñ_max_p` are kept (all of them, `ñ ≤ n_max`, if `ñ_max_p` is not given). The channels
//! are the pair states `|ñ_a m_a⟩|ñ_b m_b⟩|l m_l⟩` symmetrised under the exchange of the molecules
//! ([`DressedRotorRotor::symmetrised_states`]), optionally of a fixed total projection and parity
//! of `l`; blocked by `l`.
//!
//! The Hamiltonian is the dressed monomer energies (asymptotic terms `rotor_energy` and `stark`),
//! the dipole–dipole interaction `μ² / r³` times its angular part
//! ([`RotorRotor::dipole_dipole`]), and an optional isotropic long-range tail (radial terms
//! `dipole_dipole` and `long_range`). The molecules are spin-free: spins given in the rotor recipe
//! are spectators, without terms of their own.
//!
//! [`RotorRotation::dressing`]: atomic_systems::rotor::RotorRotation::dressing

use std::sync::Arc;

use atomic_systems::interactions::Interactions;
use atomic_systems::orbital::{
    OrbitalParity,
    OrbitalRecipe,
};
use atomic_systems::rotor::{
    RotorRecipe,
    RotorRotation,
};
use atomic_systems::rotor_rotor::{
    DressedRotorRotor,
    RotorRotor,
    RotorRotorRecipe,
};
use cc_calculations::{
    Calculations,
    Inputs,
    ModifierRecipe,
    ModifierRegistry,
    Problem,
    ProblemInputs,
};
use cc_system::{
    Channels,
    GraphBuilder,
    Node,
    Parameters,
    RadialTerm,
    System,
    SystemBuilder,
    derived,
};
use coupled_chan::DynInteraction;
use coupled_chan::dispersion::PowerLaw;
use coupled_chan::multi_channel::Matrix;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::FactorSpace;
use hilbert_space::product_transform::{
    Symmetrised,
    TransformedBasis,
};
use serde::Deserialize;
use spin_algebra::half_integer::HalfI32;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    ElectricDipole,
    ElectricField,
    Energy,
    Mass,
};

use crate::problems::common::{
    ScanProblem,
    Structure,
    au,
    au_node,
    scan_calculations,
};

/// The basis recipe: the molecule, its dressed states, the partial waves and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingBasis {
    /// the molecule, the same for both of the pair
    pub rotor: RotorRecipe,
    /// largest rotational quantum number `n` of the field-free states the dressed states are made
    /// of
    pub n_max: u32,
    /// largest `ñ` of the dressed states of each molecule in the channels, all `ñ ≤ n_max` if
    /// absent
    #[serde(default)]
    pub n_tilde_max_p: Option<u32>,
    /// partial waves of the relative motion
    pub l: OrbitalRecipe,
    /// total projection of the selected states, all if absent
    #[serde(default)]
    #[schemars(with = "Option<atomic_systems::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
    /// parity of `l` of the selected states
    #[serde(default)]
    pub l_parity: OrbitalParity,
}

/// The parameters of the Hamiltonian.
#[derive(Debug, Clone, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingParams {
    #[serde(default)]
    pub electric_field: Scalar<ElectricField>,
    pub red_mass: Scalar<Mass>,

    /// rotational constant `B` of the molecule
    pub rot_const: Scalar<Energy>,
    /// dipole moment `μ` of the molecule along its axis
    pub dipole: Scalar<ElectricDipole>,

    /// isotropic long-range interaction added to the dipole–dipole one, usually the dispersion
    /// `−C₆ / r⁶`
    #[serde(default)]
    pub long_range: Option<Interactions>,
}

type MoleculeShieldingInputs = ProblemInputs<MoleculeShieldingProblem>;

/// Basis modifiers `l`, `n_max` and `n_tilde_max_p`; parameter modifiers `electric_field` and
/// `red_mass`, both of which bound-state searches may vary; levels over `electric_field`.
impl ScanProblem for MoleculeShieldingProblem {
    fn basis_mods<C: 'static>() -> ModifierRegistry<MoleculeShieldingInputs, C> {
        ModifierRegistry::new()
            .with("l", ModifierRecipe::set_input(|i: &MoleculeShieldingInputs| i.basis.l))
            .with(
                "n_max",
                ModifierRecipe::set_input(|i: &MoleculeShieldingInputs| i.basis.n_max),
            )
            .with(
                "n_tilde_max_p",
                ModifierRecipe::update_input(
                    |i: &MoleculeShieldingInputs| i.basis.n_tilde_max_p,
                    |n_tilde_max: &mut Option<u32>, n: &u32| *n_tilde_max = Some(*n),
                ),
            )
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<MoleculeShieldingInputs, C> {
        Self::bound_search_mods()
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<MoleculeShieldingInputs, C> {
        Self::levels_mods().with(
            "red_mass",
            ModifierRecipe::set_input(|i: &MoleculeShieldingInputs| i.params.red_mass),
        )
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<MoleculeShieldingInputs, C> {
        ModifierRegistry::new().with(
            "electric_field",
            ModifierRecipe::set_input(|i: &MoleculeShieldingInputs| i.params.electric_field),
        )
    }
}

pub struct MoleculeShieldingProblem {
    calculations: Calculations<Self>,
}

impl Default for MoleculeShieldingProblem {
    fn default() -> Self {
        Self::new()
    }
}

impl MoleculeShieldingProblem {
    pub fn new() -> Self {
        Self {
            calculations: scan_calculations(),
        }
    }
}

/// Returns the Hamiltonian `B n² − μ F cos θ` of the rotation `rotation` in a field, with
/// `rot_const = B` and `stark = μ F`.
fn monomer_hamiltonian(rotation: &RotorRotation, rot_const: f64, stark: f64) -> FactorOperator {
    rotation.rot_energy() * rot_const + rotation.stark_effect() * stark
}

type Nodes = (
    Node<Structure<RotorRotor>>,
    Node<DressedRotorRotor>,
    Node<TransformedBasis<u32, Symmetrised>>,
);

/// Registers the asymptotic term `name`: the factor `factor` times the angular blocks of
/// `operator` of the undressed pair, carried to the dressed pair, in the channel basis.
fn dressed_term(
    builder: &mut SystemBuilder<MoleculeShieldingInputs>,
    name: &str,
    factor: Node<f64>,
    (structure, dressed, basis): Nodes,
    operator: impl Fn(&RotorRotor) -> FactorOperator + Send + Sync + 'static,
) {
    let channels = builder.channels();
    let blocks = builder.graph().derived_no_eq(move |cx| {
        let (_, pair) = &*cx.get(structure);
        let dressed_operator = cx.get(dressed).operator(&operator(pair));
        let blocks = dressed_operator.assemble_transformed_blocks(&cx.get(basis));

        cx.get(channels).angular_blocks(blocks)
    });

    builder.asymptotic_term(name, factor, blocks);
}

impl Problem for MoleculeShieldingProblem {
    type BasisRecipe = MoleculeShieldingBasis;
    type Params = MoleculeShieldingParams;

    const NAME: &str = "molecule shielding";

    const DESCRIPTION: &str = "Two identical polar molecules in a static electric field";

    fn build(mut graph: GraphBuilder, inputs: MoleculeShieldingInputs) -> System<MoleculeShieldingInputs> {
        let Inputs {
            basis:
                MoleculeShieldingBasisInputs {
                    rotor,
                    n_max,
                    n_tilde_max_p,
                    l,
                    projection,
                    l_parity,
                },
            params:
                MoleculeShieldingParamsInputs {
                    electric_field,
                    red_mass,
                    rot_const,
                    dipole,
                    long_range,
                },
        } = inputs;

        let structure: Node<Structure<RotorRotor>> = derived!(graph, no_eq, |rotor, n_max, l| {
            let recipe = RotorRotorRecipe {
                rotor_a: (*rotor).clone(),
                rotor_b: (*rotor).clone(),
                n_max: *n_max,
                l: *l,
            };
            let mut space = FactorSpace::new();
            let pair = RotorRotor::push(&mut space, &recipe);

            (Arc::new(space), pair)
        });

        let rot_energy_factor = au_node(&mut graph, rot_const);
        let stark_factor = derived!(graph, |electric_field, dipole| au(&electric_field) * au(&dipole));
        let dressed = derived!(graph, no_eq, |structure,
                                              rot_energy_factor,
                                              stark_factor,
                                              n_max,
                                              n_tilde_max_p| {
            let (space, pair) = &*structure;
            let hamiltonian = monomer_hamiltonian(&pair.rotor_a.rot, *rot_energy_factor, *stark_factor);

            // the molecules are identical, so rotor `b` is dressed alike; `ñ ≤ n_max` keeps all
            pair.dressed(space, &hamiltonian, None, n_tilde_max_p.unwrap_or(*n_max))
        });

        let basis = derived!(graph, no_eq, |dressed, projection, l_parity| {
            let space = dressed.space();
            let selected = space.select_unblocked(|x| {
                projection.is_none_or(|m| dressed.projection(x) == m) && l_parity.allows(dressed.l(x))
            });
            let states = dressed.symmetrised_states(&selected);

            selected.transformed(states, |s| space.label(selected.element(s.state), dressed.l).l_value())
        });
        let channels = derived!(graph, |basis| Channels::of_transformed(&basis, |&l| l));
        let red_mass = au_node(&mut graph, red_mass);

        let dipole_dipole_masking = derived!(graph, no_eq, |structure, dressed, basis| {
            let (_, pair) = &*structure;
            dressed.operator(&pair.dipole_dipole()).assemble_transformed(&basis)
        });
        let dipole_dipole = derived!(graph, no_eq, |dipole| {
            DynInteraction::new(PowerLaw::new(au(&dipole).powi(2), -3))
        });
        let long_range_terms = derived!(graph, no_eq, |channels, long_range| {
            (long_range.iter())
                .map(|curve| RadialTerm {
                    name: "long_range".into(),
                    masking: Arc::new(Matrix::identity(channels.size(), channels.size())),
                    curve: curve.interactions(),
                })
                .collect::<Vec<_>>()
        });

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        let nodes = (structure, dressed, basis);
        dressed_term(&mut builder, "rotor_energy", rot_energy_factor, nodes, |pair| {
            pair.rotor_a.rot.rot_energy() + pair.rotor_b.rot.rot_energy()
        });
        dressed_term(&mut builder, "stark", stark_factor, nodes, |pair| {
            pair.rotor_a.rot.stark_effect() + pair.rotor_b.rot.stark_effect()
        });

        builder.radial_term("dipole_dipole", dipole_dipole_masking, dipole_dipole);
        builder.radial_terms(long_range_terms);

        builder.build()
    }

    fn calculations(&self) -> &Calculations<Self> {
        &self.calculations
    }
}

#[cfg(test)]
mod tests {
    use cc_calculations::modifier::ModifierLookup;
    use hilbert_space::faer::Side;
    use serde_json::json;

    use super::*;

    /// A spin-free molecule with `B = 10 GHz` and `μ = 3 D` (`μF ≈ 1.5 B` at `10 kV/cm`), `n ≤ 6`,
    /// `ñ ≤ 1`, `l ≤ 2` with all projections, total projection 0.
    fn inputs(long_range: Option<serde_json::Value>) -> (MoleculeShieldingBasis, MoleculeShieldingParams) {
        let basis = json!({
            "rotor": { "name": "M", "s": 0.0, "i_a": 0.0, "i_b": 0.0 },
            "n_max": 6,
            "n_tilde_max_p": 1,
            "l": { "l_max_projections": 2 },
            "projection": 0.0
        });
        let params = json!({
            "electric_field": [10.0, "kV/cm"],
            "red_mass": [30.0, "u"],
            "rot_const": [10.0, "GHz"],
            "dipole": [3.0, "D"],
            "long_range": long_range
        });

        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    /// The energies of the dressed states `ñ ≤ n_tilde_max` of a molecule with rotational states
    /// `n ≤ n_max`, from its Hamiltonian diagonalised per `m_n`.
    fn monomer_energies(n_max: u32, n_tilde_max: u32, rot_const: f64, stark: f64) -> Vec<f64> {
        let mut space = FactorSpace::new();
        let rotation = RotorRotation::push(&mut space, n_max);
        let basis = Arc::new(space).select(|_| true, |x| x[rotation.n].m);
        let blocks = monomer_hamiltonian(&rotation, rot_const, stark).assemble_blocks(&basis);

        (basis.blocks().iter().zip(blocks))
            .flat_map(|(block, matrix)| {
                let mut energies = matrix.self_adjoint_eigenvalues(Side::Lower).unwrap();
                energies.sort_by(f64::total_cmp);
                let lowest_n = block.key().double_value().unsigned_abs() / 2;
                let kept = (n_tilde_max + 1).saturating_sub(lowest_n) as usize;

                energies.into_iter().take(kept)
            })
            .collect()
    }

    /// Checks that the asymptotic Hamiltonian of `system` is diagonal, with every diagonal element
    /// the sum of the energies of two dressed molecules and every such sum present.
    fn assert_thresholds(system: &mut System<MoleculeShieldingInputs>, params: &MoleculeShieldingParams) {
        let rot_const = au(&params.rot_const);
        let stark = au(&params.electric_field) * au(&params.dipole);
        let monomer = monomer_energies(6, 1, rot_const, stark);
        let pairs: Vec<f64> = (monomer.iter()).flat_map(|a| monomer.iter().map(move |b| a + b)).collect();
        let tolerance = 1e-12 * rot_const;

        let asymptotic = system.asymptotic();
        let mut thresholds = vec![];
        for block in &asymptotic.blocks {
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    if i == j {
                        thresholds.push(block[(i, i)]);
                    } else {
                        assert!(block[(i, j)].abs() < tolerance, "off-diagonal {}", block[(i, j)]);
                    }
                }
            }
        }

        let contains = |values: &[f64], x: f64| values.iter().any(|v| (v - x).abs() < tolerance);
        assert!(thresholds.iter().all(|&e| contains(&pairs, e)));
        // every pair of dressed states has `|m_a + m_b| ≤ 2` and a symmetric channel of `M = 0`:
        // `l = 2`, `m_l = −m_a − m_b` for equal states (even `l`), any `l ≥ |m_a + m_b|` otherwise
        assert!(pairs.iter().all(|&e| contains(&thresholds, e)));
    }

    #[test]
    fn test_system() {
        let (basis, params) = inputs(None);
        let mut system = MoleculeShieldingProblem::system(basis, params.clone());

        // bosons, `l = 0`, `M = 0`: |00⟩|00⟩, |10⟩|10⟩, |1 ±1⟩|1 ∓1⟩ and |00⟩|10⟩ symmetrised
        assert_eq!(system.channels().l(), [0, 1, 2]);
        assert_eq!(system.channels().sizes()[0], 4);
        let names: Vec<Box<str>> = system.radial_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, [Box::<str>::from("dipole_dipole")]);
        let names: Vec<Box<str>> = system.asymptotic_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["rotor_energy", "stark"].map(Box::<str>::from));

        assert_thresholds(&mut system, &params);

        // the dipole–dipole interaction conserves the parity of `l` and is symmetric
        let channels = system.channels();
        let masking = &system.radial_terms()[0].masking;
        let (l0, l1) = (channels.sizes()[0], channels.sizes()[1]);
        let between_parities = masking.submatrix(0, l0, l0, l1);
        assert!(between_parities.norm_max() == 0.0);
        assert!((masking.as_ref() - masking.transpose()).norm_max() < 1e-15);
        assert!(masking.norm_max() > 0.1);
    }

    #[test]
    fn test_long_range() {
        let tail = json!({ "lenard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } });
        let (basis, params) = inputs(Some(tail));
        let mut system = MoleculeShieldingProblem::system(basis, params);

        let terms = system.radial_terms();
        let names: Vec<&str> = terms.iter().map(|term| &*term.name).collect();
        assert_eq!(names, ["dipole_dipole", "long_range"]);
        let size = system.channels().size();
        assert_eq!(*terms[1].masking, Matrix::identity(size, size));
    }

    #[test]
    fn test_modifiers() {
        let (basis, mut params) = inputs(None);
        let mut system = MoleculeShieldingProblem::system(basis, params.clone());

        let field = MoleculeShieldingProblem::params_mods::<()>()
            .create("electric_field", json!([30.0, "kV/cm"]))
            .unwrap();
        field.apply(&mut system.inputs_mut(), &mut ());
        params.electric_field = serde_json::from_value(json!([30.0, "kV/cm"])).unwrap();
        assert_thresholds(&mut system, &params);

        let l = MoleculeShieldingProblem::basis_mods::<()>()
            .create("l", json!({ "single": 0 }))
            .unwrap();
        l.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().l(), [0]);

        // `ñ = 0` only: |00⟩|00⟩
        let n_tilde_max = MoleculeShieldingProblem::basis_mods::<()>()
            .create("n_tilde_max_p", json!(0))
            .unwrap();
        n_tilde_max.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().sizes(), [1]);
    }

    #[test]
    fn test_all_dressed_states() {
        let (mut basis, params) = inputs(None);
        basis.n_max = 2;
        basis.n_tilde_max_p = None;
        basis.l = OrbitalRecipe::Single(0);
        let mut system = MoleculeShieldingProblem::system(basis, params);

        // `3 − |m|` dressed states per `m`, so 19 ordered pairs with `m_a + m_b = 0`, of which 3
        // pair a state with itself; (19 + 3) / 2 symmetric states
        assert_eq!(system.channels().sizes(), [11]);
    }
}
