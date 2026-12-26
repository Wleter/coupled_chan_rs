//! `molecule shielding`: two identical polar molecules in a static electric field, coupled by
//! the dipole–dipole interaction of their dipole moments along the molecular axes (Mukherjee,
//! Frye, Le Sueur, Tarbutt, Hutson, Phys. Rev. Research 5, 033097 (2023),
//! <https://doi.org/10.1103/PhysRevResearch.5.033097>).
//!
//! Each molecule is a rigid rotor with rotational constant `B` and dipole moment `μ` in the field
//! `F` along `z`, with the Hamiltonian `B n² − μ F cos θ`. Its rotational states `n ≤ n_max` are
//! dressed by the field to the eigenstates `|ñ m_n⟩` ([`RotorRotation::dressing`]), of which those
//! with `ñ ≤ ñ_max_p` are kept (all of them, `ñ ≤ n_max`, if `ñ_max_p` is not given). The channels
//! are the pair states `|ñ_a m_a⟩|ñ_b m_b⟩|l m_l⟩` symmetrised under the exchange of the molecules
//! ([`DressedRotorRotor::symmetrised_states`]), optionally of a fixed total projection and parity
//! of `l`; blocked by `l`. They are named by `l`, `m_l` and the dressed states of the molecules,
//! `n_a`, `m_a`, `n_b`, `m_b` with `n = ñ` ([`DressedRotorRotor::channel_states`]).
//!
//! The Hamiltonian is the dressed monomer energies (asymptotic terms `rotor_energy` and `stark`),
//! the dipole–dipole interaction `μ² / r³` times its angular part
//! ([`RotorRotor::dipole_dipole`]), and an optional isotropic long-range tail (radial terms
//! `dipole_dipole` and `long_range`). The molecules are spin-free: spins given in the rotor recipe
//! are spectators, without terms of their own.
//!
//! If `ñ_max_q` is given, the excluded pair states `Q`, with both `ñ ≤ ñ_max_q` but not both
//! `ñ ≤ ñ_max_p`, add the Van Vleck correction ([`van_vleck_in_eigenbases`]) of the
//! dipole–dipole coupling between the channels and `Q`, the radial term `van_vleck` of
//! `μ⁴ / r⁶`. `Q` is selected and symmetrised like the channels, with the same partial waves,
//! projection and parity of `l`, so the correction accounts for the excluded dressed states only,
//! not for higher partial waves. It is computed with the monomer energies alone as the
//! unperturbed Hamiltonian, whose eigenstates the dressed pair states are, so it holds where the
//! dipole–dipole coupling is small compared to the gaps between the channels and `Q`; it panics
//! at fields where a pair energy of `Q` equals one of the channels.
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
use hilbert_space::factor_space::{
    FactorSpace,
    ProductLabels,
};
use hilbert_space::perturbation::van_vleck_in_eigenbases;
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
    #[serde(flatten)]
    pub rotor: RotorRecipe,
    /// largest rotational quantum number `n` of the field-free states the dressed states are made
    /// of
    pub n_max: u32,
    /// largest `ñ` of the dressed states of each molecule in the channels, all `ñ ≤ n_max` if
    /// absent
    #[serde(default)]
    pub n_tilde_max_p: Option<u32>,
    /// largest `ñ` of the dressed states of each molecule in the excluded states that add the Van
    /// Vleck term, no such term if absent; it has no states unless it exceeds `n_tilde_max_p`
    #[serde(default)]
    pub n_tilde_max_q: Option<u32>,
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

/// Basis modifiers `l`, `n_max`, `n_tilde_max_p` and `n_tilde_max_q`; parameter modifiers
/// `electric_field` and `red_mass`, both of which bound-state searches may vary; levels over
/// `electric_field`.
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
            .with(
                "n_tilde_max_q",
                ModifierRecipe::update_input(
                    |i: &MoleculeShieldingInputs| i.basis.n_tilde_max_q,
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

/// Returns the energies of the states of `basis`, states of the dressed pair `dressed`, under the
/// sum of the monomer Hamiltonians ([`monomer_hamiltonian`]) of both rotors of `pair`.
///
/// The dressed states are eigenstates of the monomer Hamiltonians, so a product state has the sum
/// of the dressed energies of its rotors, and the Hamiltonian is diagonal in `basis`: the product
/// states of a symmetrised state differ only by the exchange and have equal energies.
fn pair_energies(
    pair: &RotorRotor,
    dressed: &DressedRotorRotor,
    basis: &TransformedBasis<u32, Symmetrised>,
    rot_const: f64,
    stark: f64,
) -> Vec<f64> {
    let monomer = dressed.operator(&monomer_hamiltonian(&pair.rotor_a.rot, rot_const, stark));
    // rotor `b` is dressed by the same transform, so these are the dressed energies of both rotors
    let energies = monomer.factor_matrix(dressed.space(), dressed.n_a.erase());

    basis
        .states()
        .map(|state| {
            let element = &basis.elements()[state.terms[0].0];

            energies[(element[dressed.n_a.index()], element[dressed.n_a.index()])]
                + energies[(element[dressed.n_b.index()], element[dressed.n_b.index()])]
        })
        .collect()
}

/// Returns the states of the dressed pair `dressed` allowed by `filter`, of the total projection
/// `projection` (any if `None`) and with `l` allowed by `l_parity`, symmetrised under the exchange
/// and blocked by `l`.
fn symmetrised_basis(
    dressed: &DressedRotorRotor,
    projection: Option<HalfI32>,
    l_parity: &OrbitalParity,
    filter: impl Fn(ProductLabels) -> bool,
) -> TransformedBasis<u32, Symmetrised> {
    let space = dressed.space();
    let selected = space.select_unblocked(|x| {
        projection.is_none_or(|m| dressed.projection(x) == m) && l_parity.allows(dressed.l(x)) && filter(x)
    });
    let states = dressed.symmetrised_states(&selected);

    selected.transformed(states, |s| space.label(selected.element(s.state), dressed.l).l_value())
}

/// Returns the larger `ñ` of the two rotors in the dressed product state `labels`.
fn larger_n_tilde(dressed: &DressedRotorRotor, labels: ProductLabels) -> u32 {
    labels[dressed.n_a].n_tilde.max(labels[dressed.n_b].n_tilde)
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
                    n_tilde_max_q,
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
        // `ñ ≤ n_max` keeps all dressed states
        let n_tilde_max_p = derived!(graph, |n_max, n_tilde_max_p| n_tilde_max_p.unwrap_or(*n_max));
        let dressed = derived!(graph, no_eq, |structure,
                                              rot_energy_factor,
                                              stark_factor,
                                              n_tilde_max_p,
                                              n_tilde_max_q| {
            let (space, pair) = &*structure;
            let hamiltonian = monomer_hamiltonian(&pair.rotor_a.rot, *rot_energy_factor, *stark_factor);
            // the channels and the excluded states are selected from the same dressed states
            let n_tilde_max = (*n_tilde_max_p).max(n_tilde_max_q.unwrap_or(0));

            // the molecules are identical, so rotor `b` is dressed alike
            pair.dressed(space, &hamiltonian, None, n_tilde_max)
        });

        let basis = derived!(graph, no_eq, |dressed, projection, l_parity, n_tilde_max_p| {
            symmetrised_basis(&dressed, *projection, &l_parity, |x| {
                larger_n_tilde(&dressed, x) <= *n_tilde_max_p
            })
        });
        // the dressed states go up to `ñ_max_q` if it is given, so `Q` is the rest of them
        let excluded_basis = derived!(graph, no_eq, |dressed, projection, l_parity, n_tilde_max_p, n_tilde_max_q| {
            n_tilde_max_q.map(|_| {
                symmetrised_basis(&dressed, *projection, &l_parity, |x| {
                    larger_n_tilde(&dressed, x) > *n_tilde_max_p
                })
            })
        });
        let channels = derived!(graph, |basis| Channels::of_transformed(&basis, |&l| l));
        let channel_states = derived!(graph, no_eq, |dressed, basis| Some(dressed.channel_states(&basis)));
        let red_mass = au_node(&mut graph, red_mass);

        let dressed_dipole_dipole = derived!(graph, no_eq, |structure, dressed| {
            let (_, pair) = &*structure;
            dressed.operator(&pair.dipole_dipole())
        });
        let dipole_dipole_masking = derived!(graph, no_eq, |dressed_dipole_dipole, basis| {
            dressed_dipole_dipole.assemble_transformed(&basis)
        });
        // `V_PQ = μ² r⁻³ A_PQ` gives the correction `μ⁴ r⁻⁶ M` with `M` from the angular part `A`
        let van_vleck_terms = derived!(graph, no_eq, |structure,
                                                      dressed,
                                                      basis,
                                                      excluded_basis,
                                                      dressed_dipole_dipole,
                                                      rot_energy_factor,
                                                      stark_factor,
                                                      dipole| {
            let Some(excluded_basis) = &*excluded_basis else {
                return vec![];
            };
            let (_, pair) = &*structure;
            // the channels and `Q` are eigenstates of the monomer Hamiltonians, so only their
            // energies are needed, not the (large, diagonal) matrices
            let energies_p = pair_energies(pair, &dressed, &basis, *rot_energy_factor, *stark_factor);
            let energies_q = pair_energies(pair, &dressed, excluded_basis, *rot_energy_factor, *stark_factor);
            let v_pq = dressed_dipole_dipole.assemble_transformed_between(&basis, excluded_basis);

            vec![RadialTerm {
                name: "van_vleck".into(),
                masking: Arc::new(van_vleck_in_eigenbases(&energies_p, &energies_q, v_pq.as_ref())),
                curve: DynInteraction::new(PowerLaw::new(au(&dipole).powi(4), -6)),
            }]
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
        builder.radial_terms(van_vleck_terms);
        builder.radial_terms(long_range_terms);
        builder.channel_states(channel_states);

        builder.build()
    }

    fn calculations(&self) -> &Calculations<Self> {
        &self.calculations
    }
}

#[cfg(test)]
mod tests {
    use cc_calculations::calculations::adiabats::AdiabatsInput;
    use cc_calculations::dependence::SingleCalc;
    use cc_calculations::modifier::ModifierLookup;
    use cc_calculations::{
        AdiabatsCalc,
        Entrance,
        collision_w_matrix,
    };
    use cc_math_utils::assert_approx_eq;
    use coupled_chan::asymptotic::AsymptoticChannels;
    use hilbert_space::faer::Side;
    use serde_json::json;

    use super::*;

    /// A spin-free molecule with `B = 10 GHz` and `μ = 3 D` (`μF ≈ 1.5 B` at `10 kV/cm`), `n ≤ 6`,
    /// `ñ ≤ 1`, `l ≤ 2` with all projections, total projection 0.
    fn inputs(long_range: Option<serde_json::Value>) -> (MoleculeShieldingBasis, MoleculeShieldingParams) {
        let basis = json!({
            "name": "M",
            "s": 0.0,
            "i_a": 0.0,
            "i_b": 0.0,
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

    /// Channels are in one state if the molecules are in the same dressed states, which have equal
    /// thresholds. The converse does not hold: `|1 1⟩|1 1⟩` and `|1 1⟩|1 −1⟩` have equal energies.
    #[test]
    fn test_asymptotic_states() {
        let (basis, params) = inputs(None);
        let mut system = MoleculeShieldingProblem::system(basis, params.clone());
        let names = system.asymptotic_states().names.clone().unwrap();
        let states = |i: usize| names.names()[i].particles.each_ref().map(|x| &x.labels);

        for entrance in 0..system.channels().size() {
            let w_matrix = collision_w_matrix(&mut system, 1e-12, &entrance.into()).unwrap();
            let channels = AsymptoticChannels::new(w_matrix.asymptote());

            for (i, channel) in channels.iter().enumerate() {
                let is_same = states(i) == states(entrance);
                assert_eq!(channel.state == channels[entrance].state, is_same, "{channel:?}, {entrance}");
                if is_same {
                    // the rounding is far below the 10 GHz between the rotational states
                    let difference = channel.threshold - channels[entrance].threshold;
                    assert!(difference.abs() < 1e-6 * au(&params.rot_const));
                }
            }
        }

        // |00⟩|00⟩, bosons with M = 0: l = 0 and 2 with m_l = 0
        let w_matrix = collision_w_matrix(&mut system, 1e-12, &0.into()).unwrap();
        let channels = AsymptoticChannels::new(w_matrix.asymptote());
        let lowest: Vec<_> = channels.iter().filter(|x| x.state == 0).map(|x| x.l).collect();
        assert_eq!(lowest, [0, 2]);
    }

    /// The threshold of `(1, 0) + (1, 0)` of two CaF molecules crosses that of `(0, 0) + (2, 0)`
    /// near 21.55 kV/cm: its index changes there and its name does not.
    #[test]
    fn test_name_across_crossing() {
        let (mut basis, mut params) = inputs(None);
        basis.n_max = 5;
        basis.n_tilde_max_p = Some(2);
        params.rot_const = serde_json::from_value(json!([10.267, "GHz"])).unwrap();
        params.dipole = serde_json::from_value(json!([3.07, "D"])).unwrap();
        let mut system = MoleculeShieldingProblem::system(basis, params);
        let electric_field = system.inputs().params.electric_field;

        let labels: Entrance =
            serde_json::from_value(json!({ "type": "labels", "n_a": 1, "m_a": 0, "n_b": 1, "m_b": 0 })).unwrap();
        // above `(0, 0)` and `(1, ±1)`
        let levels: Entrance = serde_json::from_value(json!({ "type": "levels", "level_a": 3, "level_b": 3 })).unwrap();
        for (field, index) in [(21.5, 3), (21.6, 4)] {
            system.set(electric_field, serde_json::from_value(json!([field, "kV/cm"])).unwrap());
            let states = system.asymptotic_states();

            assert_eq!(labels.index(&states).unwrap(), index, "{field} kV/cm");
            assert_eq!(levels.index(&states).unwrap(), index, "{field} kV/cm");
        }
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

        // the channels stay, the Van Vleck term is added
        let sizes = system.channels().sizes().to_vec();
        let n_tilde_max = MoleculeShieldingProblem::basis_mods::<()>()
            .create("n_tilde_max_q", json!(2))
            .unwrap();
        n_tilde_max.apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.channels().sizes(), sizes);
        let terms = system.radial_terms();
        assert_eq!(&*terms[1].name, "van_vleck");
        assert!(terms[1].masking.norm_max() > 0.0);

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

    /// Returns the lowest `count` adiabats of `system` at the distance `distance` in bohr.
    fn lowest_adiabats(system: &mut System<MoleculeShieldingInputs>, distance: f64, count: usize) -> Vec<f64> {
        let mut input = AdiabatsInput {
            distance: serde_json::from_value(json!([distance, "bohr"])).unwrap(),
            entrance: None,
        };
        let adiabats = AdiabatsCalc.calculate(system, &mut input).into_iter().next().unwrap();
        let mut adiabats = adiabats.unwrap().0;
        adiabats.sort_by(f64::total_cmp);
        adiabats.truncate(count);

        adiabats
    }

    /// The channels `ñ ≤ 1` with the Van Vleck correction from `ñ ≤ 4` against the channels
    /// `ñ ≤ 4`: the lowest adiabats differ by the dipole–dipole coupling within `Q` and to third
    /// order, `O(r⁻⁹)`, instead of `O(r⁻⁶)` without the correction.
    #[test]
    fn test_van_vleck() {
        let (mut basis, params) = inputs(None);
        let mut small = MoleculeShieldingProblem::system(basis.clone(), params.clone());
        basis.n_tilde_max_q = Some(4);
        let mut corrected = MoleculeShieldingProblem::system(basis.clone(), params.clone());
        basis.n_tilde_max_p = Some(4);
        basis.n_tilde_max_q = None;
        let mut large = MoleculeShieldingProblem::system(basis, params.clone());

        let size = small.channels().size();
        assert_eq!(corrected.channels().size(), size);
        let names: Vec<Box<str>> = corrected.radial_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["dipole_dipole", "van_vleck"].map(Box::<str>::from));

        // largest difference of the lowest adiabats from those of `large`, in units of `B`
        let rot_const = au(&params.rot_const);
        let mut errors = |distance: f64| {
            let reference = lowest_adiabats(&mut large, distance, size);
            [&mut small, &mut corrected].map(|system| {
                let adiabats = lowest_adiabats(system, distance, size);
                let error = (adiabats.iter().zip(&reference)).fold(0.0, |max: f64, (a, b)| max.max((a - b).abs()));

                error / rot_const
            })
        };
        let [small_coarse, corrected_coarse] = errors(400.0);
        let [small_fine, corrected_fine] = errors(800.0);

        // at 400 bohr: 5.1e-5 without and 2.4e-8 with the correction; orders 5.96 and 8.81
        assert!(
            corrected_coarse < 1e-3 * small_coarse,
            "{corrected_coarse:e} vs {small_coarse:e}"
        );
        assert_approx_eq!((small_coarse / small_fine).log2(), 6.0, 0.02, "order without the correction");
        assert_approx_eq!(
            (corrected_coarse / corrected_fine).log2(),
            9.0,
            0.03,
            "order with the correction"
        );
    }

    /// `Q` has no states if `ñ_max_q ≤ ñ_max_p`, so the correction vanishes.
    #[test]
    fn test_van_vleck_empty() {
        let (mut basis, params) = inputs(None);
        basis.n_tilde_max_q = Some(1);
        let mut system = MoleculeShieldingProblem::system(basis, params);

        let terms = system.radial_terms();
        assert_eq!(&*terms[1].name, "van_vleck");
        assert!(terms[1].masking.norm_max() == 0.0);
    }
}
