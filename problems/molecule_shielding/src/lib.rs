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
//! ([`DressedRotorRotor::symmetrised`]), optionally of a fixed total projection and parity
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
//! The same molecules dressed by microwave fields are the problem [`microwave`].
//!
//! [`RotorRotation::dressing`]: coupled_chan_rs::atomic_systems::rotor::RotorRotation::dressing

pub mod microwave;

use std::sync::Arc;

use coupled_chan_rs::atomic_systems::orbital::OrbitalRecipe;
use coupled_chan_rs::atomic_systems::rotor::{
    RotorRecipe,
    RotorRotation,
};
use coupled_chan_rs::atomic_systems::rotor_rotor::{
    DressedRotorRotor,
    RotorRotor,
    RotorRotorRecipe,
};
use coupled_chan_rs::atomic_systems::selection::StateSelection;
use coupled_chan_rs::cc_system::{
    Input,
    NameFields,
    Node,
    RadialTerm,
    ScalarSource,
    au,
};
use coupled_chan_rs::coupled_chan::DynInteraction;
use coupled_chan_rs::coupled_chan::dispersion::PowerLaw;
use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
use coupled_chan_rs::hilbert_space::factor_operator::FactorOperator;
use coupled_chan_rs::hilbert_space::factor_space::{
    Basis,
    ProductState,
};
use coupled_chan_rs::hilbert_space::perturbation::van_vleck_in_eigenbases;
use coupled_chan_rs::prelude::*;
use serde::Deserialize;

/// The basis recipe: the molecule, its dressed states, the partial waves and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingBasis {
    /// the molecule, the same for both of the pair
    #[serde(flatten)]
    pub rotor: RotorRecipe,
    /// largest rotational quantum number `n` of the field-free states the dressed states are made
    /// of
    #[parameter(scan)]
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
    #[parameter(scan)]
    pub l: OrbitalRecipe,
    #[serde(flatten)]
    pub selection: StateSelection,
}

/// The parameters of the Hamiltonian.
#[derive(Debug, Clone, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingParams {
    /// static electric field
    #[parameter(scan(levels, bound_search))]
    #[serde(default)]
    pub electric_field: Scalar<ElectricField>,
    /// reduced mass of the molecules
    #[parameter(scan(bound_search))]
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

/// Two identical polar molecules in a static electric field.
///
/// Basis modifiers `l`, `n_max`, `n_tilde_max_p` and `n_tilde_max_q`; parameter modifiers
/// `electric_field` and `red_mass`, both of which bound-state searches may vary; levels over
/// `electric_field`.
pub struct MoleculeShieldingProblem;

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
    basis: &Basis<u32>,
    rot_const: f64,
    stark: f64,
) -> Vec<f64> {
    // rotor `b` is dressed alike, so these are the dressed energies of both rotors
    let monomer = monomer_hamiltonian(&pair.rotor_a.rot, rot_const, stark);
    let energies = monomer.factor_matrix(dressed.space(), dressed.n_a.erase());

    (0..basis.len())
        .map(|state| {
            let (product, _) = basis.terms(state).next().expect("states have terms");

            let [energy_a, energy_b] = [dressed.n_a, dressed.n_b].map(|n| {
                let i = product.index_of(n);

                energies[(i, i)]
            });

            energy_a + energy_b
        })
        .collect()
}

/// Returns the states of the dressed pair `dressed` allowed by `selection` and `filter`,
/// symmetrised under the exchange and blocked by `l`.
fn symmetrised_basis(
    dressed: &DressedRotorRotor,
    selection: &StateSelection,
    filter: impl Fn(ProductState) -> bool,
) -> Basis<u32> {
    let selected = dressed.space().select(
        |x| selection.allows(dressed.projection(x), dressed.l(x)) && filter(x),
        |x| dressed.l(x),
    );

    dressed.symmetrised(&selected)
}

/// Registers the terms of a pair of polar molecules in a static field, given by `pair` from the
/// structure of `builder`: `rotor_energy` and `stark` of both monomer Hamiltonians
/// ([`monomer_hamiltonian`]), with their factors `B` and `μ F`, and `dipole_dipole`.
fn pair_terms<I, S: Send + Sync + 'static>(
    builder: &mut HamiltonianBuilder<I, S>,
    pair: fn(&S) -> &RotorRotor,
    rot_energy_factor: Node<f64>,
    stark_factor: Node<f64>,
    dipole: Input<Scalar<ElectricDipole>>,
) {
    let dipole_dipole = derived!(builder.graph(), no_eq, |dipole| {
        DynInteraction::new(PowerLaw::new(au(&dipole).powi(2), -3))
    });

    builder.asymptotic_term("rotor_energy", rot_energy_factor, move |structure| {
        let RotorRotor { rotor_a, rotor_b, .. } = pair(structure);

        rotor_a.rot.rot_energy() + rotor_b.rot.rot_energy()
    });
    builder.asymptotic_term("stark", stark_factor, move |structure| {
        let RotorRotor { rotor_a, rotor_b, .. } = pair(structure);

        rotor_a.rot.stark_effect() + rotor_b.rot.stark_effect()
    });
    builder.radial_term("dipole_dipole", dipole_dipole, move |structure| {
        pair(structure).dipole_dipole()
    });
}

/// Registers the isotropic radial term `long_range` if its curve is given.
fn long_range_term<I, S: Send + Sync + 'static>(
    builder: &mut HamiltonianBuilder<I, S>,
    long_range: Input<Option<Interactions>>,
) {
    let system = builder.system();
    let channels = system.channels();
    let terms = derived!(system.graph(), no_eq, |channels, long_range| {
        (long_range.iter())
            .map(|curve| RadialTerm {
                name: "long_range".into(),
                masking: Arc::new(Matrix::identity(channels.size(), channels.size())),
                curve: curve.interactions(),
            })
            .collect::<Vec<_>>()
    });

    system.radial_terms(terms);
}

/// Returns the larger `ñ` of the two rotors in the dressed product state `labels`.
fn larger_n_tilde(dressed: &DressedRotorRotor, labels: ProductState) -> u32 {
    labels[dressed.n_a].n_tilde.max(labels[dressed.n_b].n_tilde)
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
                    selection,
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

        let recipe = derived!(graph, |rotor, n_max, l| RotorRotorRecipe {
            rotor_a: (*rotor).clone(),
            rotor_b: (*rotor).clone(),
            n_max: *n_max,
            l: *l,
        });
        let structure = structure_node(&mut graph, recipe, RotorRotor::push);

        let rot_energy_factor = rot_const.au_node(&mut graph);
        let stark_factor = (electric_field, dipole).au_node(&mut graph);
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

        let basis = derived!(graph, no_eq, |dressed, selection, n_tilde_max_p| {
            symmetrised_basis(&dressed, &selection, |x| larger_n_tilde(&dressed, x) <= *n_tilde_max_p)
        });
        // the dressed states go up to `ñ_max_q` if it is given, so `Q` is the rest of them
        let excluded_basis = derived!(graph, no_eq, |dressed, selection, n_tilde_max_p, n_tilde_max_q| {
            n_tilde_max_q.map(|_| symmetrised_basis(&dressed, &selection, |x| larger_n_tilde(&dressed, x) > *n_tilde_max_p))
        });
        let channel_states = derived!(graph, no_eq, |dressed, basis| Some(dressed.channel_states(&basis)));

        // `V_PQ = μ² r⁻³ A_PQ` gives the correction `μ⁴ r⁻⁶ M` with `M` from the angular part `A`
        let van_vleck_terms = derived!(graph, no_eq, |structure,
                                                      dressed,
                                                      basis,
                                                      excluded_basis,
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
            let v_pq = pair.dipole_dipole().assemble_between(&basis, excluded_basis);

            vec![RadialTerm {
                name: "van_vleck".into(),
                masking: Arc::new(van_vleck_in_eigenbases(&energies_p, &energies_q, v_pq.as_ref())),
                curve: DynInteraction::new(PowerLaw::new(au(&dipole).powi(4), -6)),
            }]
        });

        // the basis is one of dressed states, in which the operators of `structure` are assembled
        let mut builder = HamiltonianBuilder::new(graph, inputs, structure, basis, red_mass);
        pair_terms(&mut builder, |pair| pair, rot_energy_factor, stark_factor, dipole);
        builder.system().radial_terms(van_vleck_terms);
        long_range_term(&mut builder, long_range);
        builder.system().channel_states(channel_states);

        builder.build()
    }

    fn channel_fields() -> Option<NameFields> {
        Some(DressedRotorRotor::all_name_fields())
    }

    fn basis_mods<C: 'static>() -> ModifierRegistry<MoleculeShieldingInputs, C> {
        MoleculeShieldingBasis::scan_mods(ScanKind::Grid, |i: &MoleculeShieldingInputs| i.basis)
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
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan_rs::cc_calculations::calculations::adiabats::AdiabatsInput;
    use coupled_chan_rs::cc_calculations::dependence::SingleCalc;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::cc_calculations::{
        AdiabatsCalc,
        Entrance,
        collision_w_matrix,
    };
    use coupled_chan_rs::coupled_chan::asymptotic::AsymptoticChannels;
    use coupled_chan_rs::hilbert_space::factor_space::FactorSpace;
    use coupled_chan_rs::hilbert_space::faer::Side;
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
        let tail = json!({ "lennard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } });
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
        let mut adiabats = adiabats.unwrap().energies;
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
