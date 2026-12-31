//! Scans of the parameters of one atom, with modifiers that only the problem of this test has:
//! identical atoms need equal parameters, which `validate` checks at every grid point.

use std::fs::{
    self,
    File,
};
use std::path::Path;

use anyhow::Result;
use arrow_ipc::reader::StreamReader;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::cast::AsArray;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::types::Float64Type;
use coupled_chan_rs::cc_calculations::record::cc_dataset::list_parts;
use coupled_chan_rs::cc_calculations::{
    DynProblem,
    ProblemInput,
};
use coupled_chan_rs::prelude::*;
use diatom_in_b_field::{
    DiatomInBFieldBasis,
    DiatomInBFieldParams,
    DiatomInBFieldProblem,
};
use serde_json::{
    Value,
    json,
};

/// [`DiatomInBFieldProblem`] with levels scans over the hyperfine constants of the atoms.
struct ScannedAtomsProblem;

type ScannedAtomsInputs = ProblemInputs<ScannedAtomsProblem>;

impl Problem for ScannedAtomsProblem {
    type BasisRecipe = DiatomInBFieldBasis;
    type Params = DiatomInBFieldParams;

    const NAME: &str = "scanned atoms";
    const DESCRIPTION: &str = "Diatom in B field with scans of the atoms";

    fn validate(basis_recipe: &DiatomInBFieldBasis, params: &DiatomInBFieldParams) -> Result<()> {
        DiatomInBFieldProblem::validate(basis_recipe, params)
    }

    fn build(graph: GraphBuilder, inputs: ScannedAtomsInputs) -> System<ScannedAtomsInputs> {
        DiatomInBFieldProblem::build(graph, inputs)
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<ScannedAtomsInputs, C> {
        DiatomInBFieldProblem::levels_mods()
            .with(
                "atom_a.a_hifi",
                ModifierRecipe::set_input(|i: &ScannedAtomsInputs| i.params.atom_a.a_hifi),
            )
            .with(
                "atom_b.a_hifi",
                ModifierRecipe::set_input(|i: &ScannedAtomsInputs| i.params.atom_b.a_hifi),
            )
    }
}

/// The levels or the error of a row.
type Levels = Result<Vec<f64>, String>;

/// Runs a levels scan over `grid` for atoms with the names `names` and the hyperfine constants
/// `a_hifi` in GHz, with the dataset in the directory `test`. Returns the result of the run and the
/// rows in the order of the grid.
fn levels(test: &str, names: [&str; 2], a_hifi: [f64; 2], grid: Option<Value>) -> (Result<()>, Vec<Levels>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("atom_scans").join(test);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }

    let atom = |name| json!({ "name": name, "s": 0.5, "i": 1.0 });
    let lennard_jones = |d_e, r_e| json!({ "lennard_jones": { "d_e": [d_e, "cm_inv"], "r_e": [r_e, "bohr"] } });
    let result = ScannedAtomsProblem.run(ProblemInput {
        problem_name: ScannedAtomsProblem::NAME.into(),
        basis_recipe: json!({
            "atom_a": atom(names[0]),
            "atom_b": atom(names[1]),
            "l": { "single": 0 },
            "projection": 1.0,
        }),
        parameters: json!({
            "b_field": [100.0, "Gauss"],
            "atom_a": { "a_hifi": [a_hifi[0], "GHz"] },
            "atom_b": { "a_hifi": [a_hifi[1], "GHz"] },
            "red_mass": [10.0, "u"],
            "pecs": { "singlet": lennard_jones(100.0, 7.0), "triplet": lennard_jones(20.0, 8.5) },
        }),
        calculation: "levels scan".into(),
        calculation_parameters: json!({ "save_filepath": dir, "grid": grid, "parallelism": "seq" }),
        worker: 0,
        workers: 1,
        replace: false,
        resume: false,
    });

    let parts = list_parts(&dir).unwrap();
    assert_eq!(parts.len(), 1);
    let rows = StreamReader::try_new(File::open(&parts[0]).unwrap(), None)
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            assert_eq!(row.num_rows(), 1);

            match row["error"].as_string::<i32>().iter().next().unwrap() {
                Some(error) => Err(error.into()),
                None => {
                    let energies = row["energies"].as_list::<i32>().value(0);
                    Ok(energies.as_primitive::<Float64Type>().values().to_vec())
                }
            }
        })
        .collect();

    (result, rows)
}

/// Returns the levels of a run without a grid.
fn single_levels(test: &str, names: [&str; 2], a_hifi: [f64; 2]) -> Levels {
    let (result, mut rows) = levels(test, names, a_hifi, None);
    result.unwrap();
    assert_eq!(rows.len(), 1);

    rows.remove(0)
}

/// The grid values of the hyperfine constant of `atom` in GHz.
fn points(atom: &str, values: &[f64]) -> Value {
    let values: Vec<Value> = values.iter().map(|x| json!([x, "GHz"])).collect();

    json!({ "type": "points", "name": format!("{atom}.a_hifi"), "values": values })
}

const VALUES: [f64; 3] = [0.5, 1.0, 1.5];

#[test]
fn test_identical_atoms() {
    let atoms = ["A", "A"];
    let expected = VALUES.map(|x| single_levels("identical_single", atoms, [x, x]));
    assert!(expected.iter().all(|levels| levels.as_ref().is_ok_and(|x| !x.is_empty())));
    assert_ne!(expected[0], expected[1]);

    let both = json!({ "type": "line", "components": [points("atom_a", &VALUES), points("atom_b", &VALUES)] });
    let (result, rows) = levels("identical_both", atoms, [1.0, 1.0], Some(both));
    result.unwrap();
    assert_eq!(rows, expected);

    // the other atom has 1 GHz
    let different = "atom_a and atom_b are identical in the basis recipe, but have different parameters";
    for atom in ["atom_a", "atom_b"] {
        let (result, rows) = levels("identical_one", atoms, [1.0, 1.0], Some(points(atom, &VALUES)));
        assert_eq!(
            result.unwrap_err().to_string(),
            "2 calculations failed, all others were saved"
        );
        assert_eq!(rows, [Err(different.into()), expected[1].clone(), Err(different.into())]);
    }
}

#[test]
fn test_different_atoms() {
    let atoms = ["A", "B"];
    let expected = VALUES.map(|x| single_levels("different_single", atoms, [x, 1.0]));
    assert_ne!(expected[0], expected[1]);

    let (result, rows) = levels("different_one", atoms, [1.0, 1.0], Some(points("atom_a", &VALUES)));
    result.unwrap();
    assert_eq!(rows, expected);
}
