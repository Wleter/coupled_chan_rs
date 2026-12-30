//! An implementation of `Calc` outside `cc_calculations`, which goes over its points itself and
//! writes a dataset with the header of the problem input.

use std::fs::{
    self,
    File,
};
use std::path::{
    Path,
    PathBuf,
};
use std::sync::Arc;

use anyhow::{
    Result,
    ensure,
};
use arrow_ipc::reader::StreamReader;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::RecordBatch;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::cast::AsArray;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::types::Float64Type;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_schema::Schema;
use coupled_chan_rs::cc_calculations::record::cc_dataset::{
    create_part,
    list_parts,
};
use coupled_chan_rs::cc_calculations::{
    Calc,
    Calculations,
    DynProblem,
    ProblemInput,
    Record,
    TypedProblemInput,
};
use coupled_chan_rs::hilbert_space::factor_diag_mel;
use coupled_chan_rs::hilbert_space::factor_space::FactorSpace;
use coupled_chan_rs::prelude::*;
use serde::Deserialize;
use serde_json::{
    Value,
    json,
};

#[derive(Clone, Deserialize, Parameters, Scan, schemars::JsonSchema)]
struct OneStateBasis {
    l: u32,
}

#[derive(Clone, Deserialize, Parameters, Scan, schemars::JsonSchema)]
struct OneStateParams {
    red_mass: f64,
    energy: f64,
}

/// One state with the energy `energy`.
struct OneStateProblem;

impl Problem for OneStateProblem {
    type BasisRecipe = OneStateBasis;
    type Params = OneStateParams;

    const NAME: &str = "one state";
    const DESCRIPTION: &str = "One state";

    fn build(mut graph: GraphBuilder, inputs: ProblemInputs<Self>) -> System<ProblemInputs<Self>> {
        let Inputs { basis, params } = inputs;
        let l = basis.l;
        let structure = structure_node(&mut graph, l, |space: &mut FactorSpace, &l| space.push_factor(vec![l]));
        let states = derived!(graph, no_eq, |structure, l| structure.0.select(|_| true, |_| *l));

        let mut builder = HamiltonianBuilder::new(graph, inputs, structure, states, params.red_mass);
        builder.asymptotic_term("energy", params.energy, |&state| factor_diag_mel!([state], |[_l]| 1.0));

        builder.build()
    }

    fn calculations() -> Calculations<Self> {
        Calculations::from([("energy changes".into(), Box::new(EnergyChangesCalc) as _)])
    }
}

#[derive(Clone, Deserialize, schemars::JsonSchema)]
struct EnergyChangesInput {
    energies: Vec<f64>,
    save_filepath: PathBuf,
}

#[derive(Record)]
struct EnergyChange {
    change: f64,
}

/// The change of the level from each value of the parameter `energy` to the next one, which needs
/// the results of two points.
struct EnergyChangesCalc;

impl Calc<OneStateProblem> for EnergyChangesCalc {
    type Input = EnergyChangesInput;

    fn run(&self, input: TypedProblemInput<OneStateBasis, OneStateParams, EnergyChangesInput>) -> Result<()> {
        ensure!(input.workers == 1 && !input.replace && !input.resume, "not supported");
        let header = input.header();
        let EnergyChangesInput { energies, save_filepath } = input.calc_parameters;

        let mut system = OneStateProblem::system(input.basis_recipe, input.parameters);
        let mut level = |energy| {
            let input = system.inputs().params.energy;
            system.set(input, energy);
            system.asymptotic_states().eigenstates.levels.asymptote[0]
        };

        let columns = EnergyChange::columns();
        let schema = Arc::new(Schema::new(columns.clone()));
        let mut part = create_part(&save_filepath, columns, header)?;
        for pair in energies.windows(2) {
            let change = level(pair[1]) - level(pair[0]);
            part.write(&RecordBatch::try_new(schema.clone(), EnergyChange { change }.row())?)?;
        }
        part.finish()?.sync()?;

        Ok(())
    }
}

#[test]
fn test_own_calc() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("own_calc");
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }

    let parameters = json!({ "red_mass": 1.0, "energy": 0.0 });
    let input = ProblemInput {
        problem_name: OneStateProblem::NAME.into(),
        basis_recipe: json!({ "l": 0 }),
        parameters: parameters.clone(),
        calculation: "energy changes".into(),
        calculation_parameters: json!({ "energies": [1.0, 3.0, 2.5], "save_filepath": dir }),
        worker: 0,
        workers: 1,
        replace: false,
        resume: false,
    };
    OneStateProblem.run(input).unwrap();

    let parts = list_parts(&dir).unwrap();
    assert_eq!(parts.len(), 1);
    let reader = StreamReader::try_new(File::open(&parts[0]).unwrap(), None).unwrap();

    let schema = reader.schema();
    let header = schema.metadata();
    let source: Value = serde_json::from_str(&header["input"]).unwrap();
    assert_eq!(source["parameters"], parameters);
    assert_eq!(header["units"], "atomic");

    let changes: Vec<f64> = reader
        .map(|row| row.unwrap()["change"].as_primitive::<Float64Type>().value(0))
        .collect();
    assert_eq!(changes, [2.0, -0.5]);
}
