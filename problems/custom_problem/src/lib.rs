//! `custom`: a system given by its matrices in the input.
//!
//! The channels are blocks of one partial wave `l` each. The Hamiltonian is
//!
//! ```text
//! H(r) = Σ unit · (product of factors) · matrix + Σ V(r) · matrix + l(l + 1) / (2 μ r²)
//! ```
//!
//! with the terms of `hamiltonian`, diagonal in `l`, those of `interactions`, which may couple
//! different `l`, and the centrifugal energy, which is not a part of the input. The `factors` are
//! numbers without a unit, named to be used in several terms and scanned. A term has the unit of
//! energy of its matrix multiplied by its factors. The Zeeman and hyperfine energy of two channels
//! are for example, with the field in Gauss and a magnetic moment of 1.4 MHz / Gauss,
//!
//! ```json5
//! factors: { b_field: 100 },
//! hamiltonian: [
//!   { name: "zeeman", unit: "MHz", factors: ["b_field"], blocks: [{ l: 0, matrix: { diagonal: [1.4, -1.4] } }] },
//!   { name: "hyperfine", unit: "MHz", blocks: [{ l: 0, matrix: [[0, 5], [5, 100]] }] },
//! ]
//! ```

mod input;

use std::collections::{
    BTreeMap,
    HashSet,
};
use std::sync::Arc;

use anyhow::{
    Context,
    Result,
    ensure,
};
use coupled_chan_rs::atomic_systems::interactions::pec::PecScaling;
use coupled_chan_rs::cc_system::{
    AsymptoticTerm,
    RadialTerm,
    ScalarSource,
    SystemBuilder,
};
use coupled_chan_rs::prelude::*;
pub use input::{
    ChannelBlock,
    Factors,
    HamiltonianBlock,
    HamiltonianTerm,
    InteractionBlock,
    InteractionTerm,
    MatrixInput,
};
use serde::Deserialize;

/// The basis recipe: the numbers of channels of the partial waves.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct CustomBasis {
    /// blocks of channels, one for each partial wave
    pub blocks: Vec<ChannelBlock>,
}

/// The parameters: the terms of the Hamiltonian.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct CustomParams {
    /// reduced mass
    #[parameter(scan(bound_search))]
    pub red_mass: Scalar<Mass>,

    /// numbers by name, which multiply the matrices of `hamiltonian`
    #[serde(default)]
    pub factors: Factors,
    /// terms of the Hamiltonian of the separated particles
    pub hamiltonian: Vec<HamiltonianTerm>,

    /// potentials with their matrices
    pub interactions: Vec<InteractionTerm>,
    /// scalings of the potentials by the names of `interactions`, not scaled if absent
    #[serde(default)]
    pub scalings: BTreeMap<Box<str>, PecScaling>,
}

type CustomInputs = ProblemInputs<CustomProblem>;

/// A system given by its matrices.
///
/// Parameter modifier `red_mass`, which bound-state searches may vary.
pub struct CustomProblem;

/// Returns an error if two of the `names` of terms are equal.
fn ensure_unique<'a>(names: impl IntoIterator<Item = &'a Box<str>>) -> Result<()> {
    let mut seen = HashSet::new();
    for name in names {
        ensure!(seen.insert(name), "two terms named {name}");
    }

    Ok(())
}

/// Returns the value converted from inputs that [`CustomProblem::validate`](Problem::validate)
/// accepts.
///
/// # Panics
///
/// Panics with the error of the conversion if the inputs were not validated.
fn validated<T>(converted: Result<T>) -> T {
    converted.unwrap_or_else(|err| panic!("invalid input of the custom problem: {err:#}"))
}

impl Problem for CustomProblem {
    type BasisRecipe = CustomBasis;
    type Params = CustomParams;

    const NAME: &str = "custom";

    const DESCRIPTION: &str = "System given by its matrices";

    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        let channels = input::channels(&basis_recipe.blocks)?;

        ensure_unique(params.hamiltonian.iter().map(|term| &term.name)).context("hamiltonian")?;
        for term in &params.hamiltonian {
            (term.angular_blocks(&channels))
                .and_then(|_| term.factor(&params.factors))
                .with_context(|| format!("hamiltonian term {}", term.name))?;
        }

        ensure_unique(params.interactions.iter().map(|term| &term.name)).context("interactions")?;
        for term in &params.interactions {
            (term.masking(&channels)).with_context(|| format!("interaction {}", term.name))?;
        }
        for name in params.scalings.keys() {
            ensure!(
                params.interactions.iter().any(|term| term.name == *name),
                "scalings: no interaction {name}"
            );
        }

        Ok(())
    }

    fn build(mut graph: GraphBuilder, inputs: CustomInputs) -> System<CustomInputs> {
        let Inputs {
            basis: CustomBasisInputs { blocks },
            params:
                CustomParamsInputs {
                    red_mass,
                    factors,
                    hamiltonian,
                    interactions,
                    scalings,
                },
        } = inputs;

        let channels = derived!(graph, |blocks| validated(input::channels(&blocks)));
        let red_mass = red_mass.au_node(&mut graph);

        // the matrices have nodes of their own, which do not depend on the factors and scalings
        let angular_blocks = derived!(graph, no_eq, |channels, hamiltonian| {
            (hamiltonian.iter())
                .map(|term| Arc::new(validated(term.angular_blocks(&channels))))
                .collect::<Vec<_>>()
        });
        let asymptotic_terms = derived!(graph, no_eq, |hamiltonian, angular_blocks, factors| {
            (hamiltonian.iter().zip(angular_blocks.iter()))
                .map(|(term, blocks)| AsymptoticTerm {
                    name: term.name.clone(),
                    factor: validated(term.factor(&factors)),
                    blocks: Arc::clone(blocks),
                })
                .collect::<Vec<_>>()
        });
        let maskings = derived!(graph, no_eq, |channels, interactions| {
            (interactions.iter())
                .map(|term| Arc::new(validated(term.masking(&channels))))
                .collect::<Vec<_>>()
        });
        let radial_terms = derived!(graph, no_eq, |interactions, maskings, scalings| {
            (interactions.iter().zip(maskings.iter()))
                .map(|(term, masking)| RadialTerm {
                    name: term.name.clone(),
                    masking: Arc::clone(masking),
                    curve: term
                        .potential
                        .scaled_interactions(scalings.get(&term.name).copied().unwrap_or_default()),
                })
                .collect::<Vec<_>>()
        });

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        builder.asymptotic_terms(asymptotic_terms);
        builder.radial_terms(radial_terms);

        builder.build()
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan_rs::atomic_systems::interactions::pec::PecScalingType;
    use coupled_chan_rs::cc_calculations::collision_w_matrix;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::cc_system::au;
    use coupled_chan_rs::coupled_chan::Interaction;
    use coupled_chan_rs::coupled_chan::multi_channel::{
        Matrix,
        WMatrix,
    };
    use serde_json::{
        Value,
        json,
    };

    use super::*;

    fn basis() -> Value {
        json!({ "blocks": [{ "l": 2, "size": 1 }, { "l": 0, "size": 2 }] })
    }

    fn params() -> Value {
        json!({
            "red_mass": [3.0, "u"],
            "factors": { "b_field": 100.0, "moment": 1.4 },
            "hamiltonian": [
                { "name": "zeeman", "unit": "MHz", "factors": ["moment", "b_field"], "blocks": [
                    { "l": 0, "matrix": { "diagonal": [1.0, -1.0] } },
                    { "l": 2, "matrix": [[1.0]] }
                ] },
                { "name": "hyperfine", "unit": "MHz", "blocks": [
                    { "l": 0, "matrix": [[0.0, 5.0], [5.0, 100.0]] }
                ] },
                { "name": "diamagnetic", "unit": "kHz", "factors": ["b_field", "b_field"], "blocks": [
                    { "l": 2, "matrix": [[2.0]] }
                ] }
            ],
            "interactions": [
                {
                    "name": "singlet",
                    "potential": { "lenard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } },
                    "blocks": [
                        { "l": [0, 0], "matrix": [[1.0, 0.3], [0.3, 0.5]] },
                        { "l": [0, 2], "matrix": [[0.1], [0.2]] }
                    ]
                },
                {
                    "name": "triplet",
                    "potential": { "lenard_jones": { "d_e": [10.0, "cm_inv"], "r_e": [9.0, "bohr"] } },
                    "blocks": [{ "l": [2, 2], "matrix": { "diagonal": [0.7] } }]
                }
            ],
            "scalings": { "singlet": { "full": 0.9 } }
        })
    }

    fn parse(basis: Value, params: Value) -> (CustomBasis, CustomParams) {
        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    fn system() -> System<CustomInputs> {
        let (basis, params) = parse(basis(), params());
        CustomProblem::validate(&basis, &params).unwrap();

        CustomProblem::system(basis, params)
    }

    /// The thresholds are the eigenvalues `m ± sqrt(d² + w²)` of `[[m + d, w], [w, m - d]]` for
    /// `l = 0`, and the sum of the terms for the only channel of `l = 2`. In MHz: Zeeman energy
    /// 140, hyperfine coupling 5 and energy 100, diamagnetic shift 20.
    #[test]
    fn test_levels() {
        let mut system = system();
        let mhz = au(&Scalar::new(1.0, Energy, "MHz"));

        let splitting = (90_f64.powi(2) + 5_f64.powi(2)).sqrt();
        let expected = [160.0, 50.0 - splitting, 50.0 + splitting];
        let states = system.asymptotic_states();
        let levels = &states.eigenstates.levels;
        assert_eq!(levels.l, [2, 0, 0]);
        for (i, expected) in expected.into_iter().enumerate() {
            assert_approx_eq!(levels.asymptote[i], expected * mhz, 1e-13, "channel {i}");
        }
        assert!(states.names.is_none());

        // the terms are kept apart, with their units and products of factors; 1e4 kHz = 10 MHz
        let terms = system.asymptotic_terms();
        let expected = [("zeeman", 140.0), ("hyperfine", 1.0), ("diamagnetic", 10.0)];
        assert_eq!(terms.len(), expected.len());
        for (term, (name, factor)) in terms.iter().zip(expected) {
            assert_eq!(&*term.name, name);
            assert_approx_eq!(term.factor, factor * mhz, 1e-14, "{name}");
        }
    }

    /// The matrices of the potentials are in the order of the blocks of the basis recipe, `l = 2`
    /// first, with the transposed blocks filled in, and the potentials have their scalings.
    #[test]
    fn test_radial_terms() {
        let mut system = system();
        assert_eq!(system.channels().l(), [2, 0]);
        assert_eq!(system.channels().sizes(), [1, 2]);

        let singlet = [[0.0, 0.1, 0.2], [0.1, 1.0, 0.3], [0.2, 0.3, 0.5]];
        let triplet = [[0.7, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        let (_, params) = parse(basis(), params());
        let scaling = PecScaling::new(0.9, PecScalingType::Full);
        let expected = [
            (
                "singlet",
                singlet,
                params.interactions[0].potential.scaled_interactions(scaling),
            ),
            ("triplet", triplet, params.interactions[1].potential.interactions()),
        ];

        let terms = system.radial_terms();
        assert_eq!(terms.len(), expected.len());
        for (term, (name, masking, curve)) in terms.iter().zip(expected) {
            assert_eq!(&*term.name, name);
            assert_eq!(*term.masking, Matrix::from_fn(3, 3, |i, j| masking[i][j]), "{name}");
            for r in [6.0, 9.0, 20.0] {
                assert_eq!(term.curve.value(r), curve.value(r), "{name}, r = {r}");
            }
        }
    }

    /// A system without interactions keeps its channels in the coupled equations.
    #[test]
    fn test_no_interactions() {
        let mut params = params();
        params["interactions"] = json!([]);
        params["scalings"] = json!({});
        let (basis, params) = parse(basis(), params);
        CustomProblem::validate(&basis, &params).unwrap();

        let mut system = CustomProblem::system(basis, params);
        let w_matrix = collision_w_matrix(&mut system, 0.0, &0.into()).unwrap();
        assert_eq!(w_matrix.size(), 3);
    }

    #[test]
    fn test_red_mass_scan() {
        let mut system = system();
        assert_eq!(system.red_mass(), au(&Scalar::new(3.0, Mass, "u")));

        let modifiers = CustomProblem::params_mods();
        (modifiers.create("red_mass", json!([4.0, "u"])).unwrap()).apply(&mut system.inputs_mut(), &mut ());
        assert_eq!(system.red_mass(), au(&Scalar::new(4.0, Mass, "u")));

        assert!(CustomProblem::bound_search_mods::<()>().contains("red_mass"));
    }

    /// Every invalid input is an error that names the term and the block.
    #[test]
    fn test_validate() {
        // the place in the input (`/basis` or `/params`), its invalid value and the error
        let cases = [
            ("/basis/blocks", json!([]), "there are no blocks of channels"),
            ("/basis/blocks/0/l", json!(0), "two blocks of channels with l = 0"),
            ("/basis/blocks/0/size", json!(0), "the block l = 2 has no channels"),
            (
                "/params/hamiltonian/1/name",
                json!("zeeman"),
                "hamiltonian: two terms named zeeman",
            ),
            (
                "/params/hamiltonian/0/blocks/0/l",
                json!(1),
                "hamiltonian term zeeman: no block of channels with l = 1, there are l = [2, 0]",
            ),
            (
                "/params/hamiltonian/0/blocks/0/l",
                json!(2),
                "hamiltonian term zeeman: block l = 2: the diagonal has 2 elements, expected 1",
            ),
            (
                "/params/hamiltonian/0/blocks/0",
                json!({ "l": 2, "matrix": [[1.0]] }),
                "hamiltonian term zeeman: the block l = 2 is given twice",
            ),
            (
                "/params/hamiltonian/1/blocks/0/matrix",
                json!([[0.0, 1.0]]),
                "hamiltonian term hyperfine: block l = 0: the matrix has 1 rows, expected 2",
            ),
            (
                "/params/hamiltonian/1/blocks/0/matrix/1",
                json!([1.0]),
                "hamiltonian term hyperfine: block l = 0: row 1 of the matrix has 1 elements, expected 2",
            ),
            (
                "/params/hamiltonian/1/blocks/0/matrix/1/0",
                json!(5.0 + 1e-8),
                "hamiltonian term hyperfine: block l = 0: the matrix is not symmetric: element (1, 0) is 5.00000001, \
                 (0, 1) is 5",
            ),
            (
                "/params/hamiltonian/0/factors/0",
                json!("a"),
                "hamiltonian term zeeman: no factor a, there are [\"b_field\", \"moment\"]",
            ),
            (
                "/params/hamiltonian/1/unit",
                json!("Gauss"),
                "hamiltonian term hyperfine: unknown unit \"Gauss\" for quantity Energy",
            ),
            (
                "/params/interactions/1/name",
                json!("singlet"),
                "interactions: two terms named singlet",
            ),
            (
                "/params/interactions/0/blocks/1/l/1",
                json!(4),
                "interaction singlet: no block of channels with l = 4",
            ),
            (
                "/params/interactions/0/blocks/0",
                json!({ "l": [2, 0], "matrix": [[0.1, 0.2]] }),
                "interaction singlet: the block l = [0, 2] is given twice, or together with its transposed one",
            ),
            (
                "/params/interactions/0/blocks/1/matrix",
                json!({ "diagonal": [1.0] }),
                "interaction singlet: block l = [0, 2]: a 2 × 1 matrix cannot be given by its diagonal",
            ),
            (
                "/params/interactions/0/blocks/0/matrix/0/1",
                json!(0.4),
                "interaction singlet: block l = [0, 0]: the matrix is not symmetric",
            ),
            (
                "/params/scalings",
                json!({ "quintet": { "full": 1.1 } }),
                "scalings: no interaction quintet",
            ),
        ];

        for (place, value, expected) in cases {
            let mut input = json!({ "basis": basis(), "params": params() });
            *input.pointer_mut(place).unwrap() = value;
            let (basis, params) = parse(input["basis"].take(), input["params"].take());

            let error = CustomProblem::validate(&basis, &params).expect_err(expected);
            let error = format!("{error:#}");
            assert!(error.starts_with(expected), "{place}: {error}");
        }
    }

    /// Elements that differ by rounding errors are symmetric, also those that should be zero.
    #[test]
    fn test_symmetry_tolerance() {
        let mut params = params();
        params["hamiltonian"][1]["blocks"][0]["matrix"] = json!([[0.0, 1e-15], [0.0, 20.0]]);
        let (basis, params) = parse(basis(), params);

        CustomProblem::validate(&basis, &params).unwrap();
    }

    #[test]
    #[should_panic(expected = "invalid input of the custom problem: no factor b_field, there are")]
    fn test_unvalidated_input() {
        let (basis, mut params) = parse(basis(), params());
        params.factors.remove("b_field");

        CustomProblem::system(basis, params).asymptotic();
    }
}
