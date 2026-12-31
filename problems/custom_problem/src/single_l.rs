//! `custom single l`: a system given by its matrices, which are the same for every partial wave.
//!
//! The Hamiltonian is that of [`CustomProblem`](crate::CustomProblem) with one block of channels,
//! whose partial wave `l` can be scanned, as for particles coupled only by isotropic potentials.
//! The matrices are given once, without `l`.
//!
//! The matrix of the separated particles does not depend on `l`, so it is diagonalised once for all
//! partial waves. Each eigenstate, with the sign that makes its largest component positive, is a
//! state of the particles. The channels are named by `l` and the number `state` of this eigenstate
//! in ascending order of energy. The channels of one state are thus the same for all `l`, also if
//! several states have equal energies, and the S matrices of different `l` can be added in
//! differential cross sections. A channel stands for its `2l + 1` equivalent projections of `l`.
//!
//! The particles are taken as distinguishable.

use std::sync::Arc;

use anyhow::{
    Context,
    Result,
    ensure,
};
use coupled_chan_rs::cc_system::{
    AsymptoticTerm,
    ChannelName,
    ChannelNames,
    ChannelStates,
    Channels,
    NameFields,
    ParticleState,
    QuantumNumber,
    RadialTerm,
    ScalarSource,
    SystemBuilder,
};
use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
use coupled_chan_rs::hilbert_space::eigenstates::signed_eigenvectors;
use coupled_chan_rs::prelude::*;
use serde::Deserialize;

use crate::input::{
    Factors,
    MatrixInput,
    Named,
    Scalings,
    energy_factor,
    ensure_scalings,
    ensure_unique,
    scaled_curve,
    validated,
};
use crate::scans;

/// The basis recipe: the number of channels and their partial wave.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct CustomSingleLBasis {
    /// partial wave of all channels
    #[parameter(scan)]
    pub l: u32,
    /// number of channels
    pub size: usize,
}

/// A term of the Hamiltonian of the separated particles, `unit` times the product of `factors`
/// times `matrix`.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleLHamiltonianTerm {
    /// name of the term
    pub name: Box<str>,
    /// unit of energy of the matrix multiplied by the factors
    pub unit: Box<str>,
    /// names of the factors that multiply the matrix, none if absent; a factor given twice is
    /// squared
    #[serde(default)]
    pub factors: Vec<Box<str>>,
    /// symmetric matrix without a unit
    pub matrix: MatrixInput,
}

impl Named for SingleLHamiltonianTerm {
    fn name(&self) -> &str {
        &self.name
    }
}

/// A potential times a matrix.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleLInteractionTerm {
    /// name of the term
    pub name: Box<str>,
    /// potential curve
    pub potential: Interactions,
    /// symmetric matrix without a unit
    pub matrix: MatrixInput,
}

impl Named for SingleLInteractionTerm {
    fn name(&self) -> &str {
        &self.name
    }
}

/// The parameters: the terms of the Hamiltonian.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct CustomSingleLParams {
    /// reduced mass
    #[parameter(scan(bound_search))]
    pub red_mass: Scalar<Mass>,

    /// numbers by name, which multiply the matrices of `hamiltonian`
    #[serde(default)]
    pub factors: Factors,
    /// terms of the Hamiltonian of the separated particles
    pub hamiltonian: Vec<SingleLHamiltonianTerm>,

    /// potentials with their matrices
    pub interactions: Vec<SingleLInteractionTerm>,
    /// scalings of the potentials by the names of `interactions`, not scaled if absent
    #[serde(default)]
    pub scalings: Scalings,
}

type CustomSingleLInputs = ProblemInputs<CustomSingleLProblem>;

/// A system given by its matrices, the same for every partial wave.
///
/// Basis modifier `l`; the other modifiers are those of [`CustomProblem`](crate::CustomProblem).
pub struct CustomSingleLProblem;

fn name_fields() -> NameFields {
    NameFields {
        relative: vec!["l".into()],
        labels: [vec!["state".into()], vec![]],
        levels: ["level_a".into(), "level_b".into()],
    }
}

/// Returns the names of the channels of the partial wave `l`. The state of the pair is that of the
/// first particle in the names, and the second particle has a single state without labels.
fn channel_names(l: u32, size: usize) -> ChannelNames {
    let names = (0..size as u32)
        .map(|state| ChannelName {
            relative: vec![QuantumNumber::from(l as i32)],
            particles: [
                ParticleState {
                    level: state,
                    labels: vec![QuantumNumber::from(state as i32)],
                },
                ParticleState {
                    level: 0,
                    labels: vec![],
                },
            ],
            degeneracy: 2 * l + 1,
        })
        .collect();

    ChannelNames::new(name_fields(), names, false)
}

fn factor<C: 'static>() -> ModifierRecipe<CustomSingleLInputs, C> {
    scans::factor(|i: &CustomSingleLInputs| i.params.factors)
}

fn potential_scaling<C: 'static>() -> ModifierRecipe<CustomSingleLInputs, C> {
    scans::potential_scaling(|i: &CustomSingleLInputs| (i.params.interactions, i.params.scalings))
}

impl Problem for CustomSingleLProblem {
    type BasisRecipe = CustomSingleLBasis;
    type Params = CustomSingleLParams;

    const NAME: &str = "custom single l";

    const DESCRIPTION: &str = "System given by its matrices, the same for every partial wave";

    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        let size = basis_recipe.size;
        ensure!(size > 0, "there are no channels");

        ensure_unique(&params.hamiltonian).context("hamiltonian")?;
        for term in &params.hamiltonian {
            (term.matrix.symmetric_matrix(size))
                .and_then(|_| energy_factor(&term.unit, &term.factors, &params.factors))
                .with_context(|| format!("hamiltonian term {}", term.name))?;
        }

        ensure_unique(&params.interactions).context("interactions")?;
        for term in &params.interactions {
            (term.matrix.symmetric_matrix(size)).with_context(|| format!("interaction {}", term.name))?;
        }

        ensure_scalings(&params.scalings, &params.interactions)
    }

    fn build(mut graph: GraphBuilder, inputs: CustomSingleLInputs) -> System<CustomSingleLInputs> {
        let Inputs {
            basis: CustomSingleLBasisInputs { l, size },
            params:
                CustomSingleLParamsInputs {
                    red_mass,
                    factors,
                    hamiltonian,
                    interactions,
                    scalings,
                },
        } = inputs;

        let channels = derived!(graph, |l, size| Channels::new(vec![*l], vec![*size]));
        let red_mass = red_mass.au_node(&mut graph);

        let matrices = derived!(graph, no_eq, |hamiltonian, size| {
            (hamiltonian.iter())
                .map(|term| validated(term.matrix.symmetric_matrix(*size)))
                .collect::<Vec<_>>()
        });
        let products = derived!(graph, |hamiltonian, factors| {
            (hamiltonian.iter())
                .map(|term| validated(energy_factor(&term.unit, &term.factors, &factors)))
                .collect::<Vec<_>>()
        });

        // the states of the particles do not depend on `l`, only the names of the channels do
        let states = derived!(graph, no_eq, |size, matrices, products| {
            let mut hamiltonian = Matrix::zeros(*size, *size);
            for (matrix, &product) in matrices.iter().zip(products.iter()) {
                hamiltonian += product * matrix;
            }

            signed_eigenvectors(hamiltonian.as_ref()).1
        });
        let channel_states = derived!(graph, no_eq, |l, size, states| {
            Some(ChannelStates {
                blocks: vec![Matrix::clone(&states)],
                names: channel_names(*l, *size),
            })
        });

        let angular_blocks = derived!(graph, no_eq, |channels, matrices| {
            (matrices.iter())
                .map(|matrix| Arc::new(channels.angular_blocks(vec![matrix.clone()])))
                .collect::<Vec<_>>()
        });
        let asymptotic_terms = derived!(graph, no_eq, |hamiltonian, angular_blocks, products| {
            (hamiltonian.iter().zip(angular_blocks.iter()).zip(products.iter()))
                .map(|((term, blocks), &factor)| AsymptoticTerm {
                    name: term.name.clone(),
                    factor,
                    blocks: Arc::clone(blocks),
                })
                .collect::<Vec<_>>()
        });
        let maskings = derived!(graph, no_eq, |interactions, size| {
            (interactions.iter())
                .map(|term| Arc::new(validated(term.matrix.symmetric_matrix(*size))))
                .collect::<Vec<_>>()
        });
        let radial_terms = derived!(graph, no_eq, |interactions, maskings, scalings| {
            (interactions.iter().zip(maskings.iter()))
                .map(|(term, masking)| RadialTerm {
                    name: term.name.clone(),
                    masking: Arc::clone(masking),
                    curve: scaled_curve(&term.potential, &term.name, &scalings),
                })
                .collect::<Vec<_>>()
        });

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        builder.asymptotic_terms(asymptotic_terms);
        builder.radial_terms(radial_terms);
        builder.channel_states(channel_states);

        builder.build()
    }

    fn channel_fields() -> Option<NameFields> {
        Some(name_fields())
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<CustomSingleLInputs, C> {
        CustomSingleLParams::scan_mods(ScanKind::Grid, |i: &CustomSingleLInputs| i.params)
            .with("factor", factor())
            .with("potential_scaling", potential_scaling())
    }

    fn bound_search_mods<C: 'static>() -> ModifierRegistry<CustomSingleLInputs, C> {
        CustomSingleLParams::scan_mods(ScanKind::BoundSearch, |i: &CustomSingleLInputs| i.params)
            .with("factor", factor())
            .with("potential_scaling", potential_scaling())
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<CustomSingleLInputs, C> {
        ModifierRegistry::new().with("factor", factor())
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::cc_system::au;
    use coupled_chan_rs::coupled_chan::coupling::RCoupling;
    use serde_json::{
        Value,
        json,
    };

    use super::*;

    fn params() -> Value {
        json!({
            "red_mass": [3.0, "u"],
            "factors": { "b_field": 100.0 },
            "hamiltonian": [
                { "name": "zeeman", "unit": "MHz", "factors": ["b_field"], "matrix": { "diagonal": [1.4, -1.4] } },
                { "name": "hyperfine", "unit": "MHz", "matrix": [[0.0, 5.0], [5.0, 100.0]] }
            ],
            "interactions": [{
                "name": "singlet",
                "potential": { "lennard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                "matrix": [[1.0, 0.3], [0.3, 0.5]]
            }]
        })
    }

    fn parse(l: u32, size: usize, params: Value) -> (CustomSingleLBasis, CustomSingleLParams) {
        (CustomSingleLBasis { l, size }, serde_json::from_value(params).unwrap())
    }

    fn system(size: usize, params: Value) -> System<CustomSingleLInputs> {
        let (basis, params) = parse(0, size, params);
        CustomSingleLProblem::validate(&basis, &params).unwrap();

        CustomSingleLProblem::system(basis, params)
    }

    fn modify(system: &mut System<CustomSingleLInputs>, name: &str, value: Value) {
        let modifiers = CustomSingleLProblem::basis_mods().extend(CustomSingleLProblem::params_mods());
        (modifiers.create(name, value).unwrap()).apply(&mut system.inputs_mut(), &mut ());
    }

    /// The channels are the analytic eigenstates of `[[140, 5], [5, -40]]` MHz, the lower one
    /// first, each with a positive largest component, for every `l`.
    #[test]
    fn test_channels() {
        let mut system = system(2, params());
        let mhz = au(&Scalar::new(1.0, Energy, "MHz"));

        // tan 2θ = 5 / 90
        let splitting = (90_f64.powi(2) + 5_f64.powi(2)).sqrt();
        let (sin, cos) = (0.5 * (5.0_f64 / 90.0).atan()).sin_cos();
        let expected = [[-sin, cos], [cos, sin]];

        for l in [0, 1, 4] {
            modify(&mut system, "l", json!(l));
            let states = system.asymptotic_states();
            let levels = &states.eigenstates.levels;
            assert_eq!(levels.l, [l, l]);
            assert_approx_eq!(levels.asymptote[0], (50.0 - splitting) * mhz, 1e-13, "l = {l}");
            assert_approx_eq!(levels.asymptote[1], (50.0 + splitting) * mhz, 1e-13, "l = {l}");
            for i in 0..2 {
                for j in 0..2 {
                    let element = states.eigenstates.transformation[(i, j)];
                    assert_approx_eq!(element, expected[i][j], 1e-13, "l = {l}, ({i}, {j})");
                }
            }

            assert!(states.signs_given);
            let names = states.names.as_ref().unwrap();
            assert_eq!(names.text(1), format!("(l = {l}, state = 1)"));
            assert!(names.names().iter().all(|name| name.degeneracy == 2 * l + 1));
            assert_eq!(names.exchange_factor(0), 1);
        }
    }

    /// States of equal energy are the same for all `l` and are different states.
    #[test]
    fn test_degenerate_states() {
        let mut params = params();
        params["hamiltonian"] = json!([{
            "name": "exchange", "unit": "GHz", "matrix": [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
        }]);
        params["interactions"][0]["matrix"] = json!({ "diagonal": [1.0, 2.0, 3.0] });
        let mut system = system(3, params);

        let first = system.asymptotic_states();
        assert_eq!(first.eigenstates.states, [0, 1, 2]);
        for l in [1, 2, 7] {
            modify(&mut system, "l", json!(l));
            let states = system.asymptotic_states();
            assert_eq!(states.eigenstates.transformation, first.eigenstates.transformation, "l = {l}");
            assert_eq!(states.eigenstates.states, first.eigenstates.states, "l = {l}");
        }
    }

    /// The system is that of the custom problem with one block of the same matrices, also after
    /// scans.
    #[test]
    fn test_custom_problem() {
        let with_blocks = |terms: &Value, l: Value| -> Value {
            (terms.as_array().unwrap().iter())
                .map(|term| {
                    let mut term = term.clone();
                    let matrix = term.as_object_mut().unwrap().remove("matrix").unwrap();
                    term["blocks"] = json!([{ "l": l, "matrix": matrix }]);
                    term
                })
                .collect()
        };
        let mut custom_params = params();
        custom_params["hamiltonian"] = with_blocks(&custom_params["hamiltonian"], json!(3));
        custom_params["interactions"] = with_blocks(&custom_params["interactions"], json!([3, 3]));
        custom_params["factors"]["b_field"] = json!(50.0);
        custom_params["scalings"] = json!({ "singlet": { "full": 1.1 } });
        let mut custom = crate::CustomProblem::system(
            serde_json::from_value(json!({ "blocks": [{ "l": 3, "size": 2 }] })).unwrap(),
            serde_json::from_value(custom_params).unwrap(),
        );

        let mut system = system(2, params());
        modify(&mut system, "l", json!(3));
        modify(&mut system, "factor", json!({ "name": "b_field", "value": 50.0 }));
        modify(
            &mut system,
            "potential_scaling",
            json!({ "interaction": "singlet", "scaling": 1.1 }),
        );

        assert_eq!(system.channels(), custom.channels());
        assert_eq!(system.red_mass(), custom.red_mass());
        assert_eq!(system.asymptotic().blocks, custom.asymptotic().blocks);
        for r in [6.0, 9.0, 20.0] {
            assert_eq!(system.coupling().value(r), custom.coupling().value(r), "r = {r}");
        }
    }

    #[test]
    fn test_validate() {
        let cases = [
            ("/hamiltonian/1/name", json!("zeeman"), "hamiltonian: two terms named zeeman"),
            (
                "/hamiltonian/1/matrix/0/1",
                json!(4.0),
                "hamiltonian term hyperfine: the matrix is not symmetric",
            ),
            (
                "/hamiltonian/1/unit",
                json!("Gauss"),
                "hamiltonian term hyperfine: unknown unit \"Gauss\"",
            ),
            (
                "/factors",
                json!({}),
                "hamiltonian term zeeman: no factor b_field, there are []",
            ),
            (
                "/interactions/0/matrix",
                json!([[1.0]]),
                "interaction singlet: the matrix has 1 rows, expected 2",
            ),
            ("/scalings", json!({ "triplet": {} }), "scalings: no interaction triplet"),
        ];
        for (place, value, expected) in cases {
            let mut params = params();
            params["scalings"] = json!({});
            *params.pointer_mut(place).unwrap() = value;
            let (basis, params) = parse(0, 2, params);

            let error = CustomSingleLProblem::validate(&basis, &params).expect_err(expected);
            assert!(format!("{error:#}").starts_with(expected), "{place}: {error:#}");
        }

        let (basis, params) = parse(0, 0, params());
        let error = CustomSingleLProblem::validate(&basis, &params).unwrap_err();
        assert_eq!(error.to_string(), "there are no channels");
    }
}
