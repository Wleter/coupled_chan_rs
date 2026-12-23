//! Calculations over parameter grids that write their results to a dataset ([`cc_dataset`]).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{
    Arc,
    Mutex,
};

use anyhow::{
    Context,
    Result,
    bail,
};
use cc_dataset::arrow_array::{
    ArrayRef,
    Float64Array,
    RecordBatch,
    StringArray,
    new_null_array,
};
use cc_dataset::arrow_schema::{
    DataType,
    Field,
    Schema,
};
use cc_dataset::{
    PartWriter,
    create_part,
};
use cc_system::System;
use serde::Deserialize;

use crate::dependence::{
    DependenceCalc,
    Execution,
    Parallelism,
    SingleCalc,
    check_failed,
};
use crate::grid::GridParams;
use crate::modifier::ModifierRegistry;
use crate::problem::{
    Calc,
    Problem,
    ProblemInputs,
    TypedProblemInput,
};

/// The column with the error of a failed calculation, null for a successful one.
const ERROR_COLUMN: &str = "error";

/// A result that is one row of a dataset.
pub trait Record {
    /// Returns the names and types of the columns.
    fn columns() -> Vec<(&'static str, DataType)>;

    /// Returns the values of the [`columns`](Self::columns), each an array of length 1.
    fn row(&self) -> Vec<ArrayRef>;
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields, rename = "DatasetCalcInput<{C}>")]
pub struct DatasetCalcInput<C> {
    /// Directory of the dataset, created if it does not exist. Every run adds its own file to it.
    pub save_filepath: PathBuf,

    #[serde(flatten)]
    pub calc: C,
    #[serde(default)]
    pub grid: Option<GridParams>,

    #[serde(default)]
    pub parallelism: Parallelism,
}

/// Runs a [`SingleCalc`] as [`DependenceCalc`] does and writes the results to a dataset, to which
/// any number of runs can add at the same time.
///
/// Every run writes one part with a row per result, as soon as it is calculated. The columns are:
///
/// - the parameters of the grid by name, in atomic units (null at points of a [`GridParams::Sum`]
///   whose component does not set the parameter);
/// - the columns of the [`Record`], null if the calculation failed;
/// - `error`, the message of a failed calculation.
///
/// The header has the problem input (`input`, JSON), the `worker` and number of `workers`, the
/// version of this crate (`code_version`) and the `units` of all numbers outside `input`.
pub struct DatasetCalc<I, S: SingleCalc<I>>(DependenceCalc<I, S>);

impl<I, S: SingleCalc<I, Data: Record>> DatasetCalc<I, S> {
    /// Creates the calculation of `single_calc` with grid values from the modifiers of
    /// `registry`.
    ///
    /// # Panics
    ///
    /// Panics if a modifier has the name of a column of the results.
    pub fn new(single_calc: S, registry: ModifierRegistry<I, S::Input>) -> Self {
        for (name, _) in result_columns::<S::Data>() {
            assert!(!registry.contains(name), "modifier {name} has the name of a result column");
        }

        Self(DependenceCalc::new(single_calc, registry))
    }

    /// Runs the calculation, writing the results to the part created by `create` from the columns,
    /// and returns the output of the finished part and the number of failed calculations.
    fn write_part<W: Write + Send>(
        &self,
        system: System<I>,
        calc: &S::Input,
        grid: Option<&GridParams>,
        execution: Execution,
        create: impl FnOnce(Vec<Field>) -> Result<PartWriter<W>>,
    ) -> Result<(W, usize)>
    where
        I: Clone,
        System<I>: Send + Clone,
    {
        let parameters = grid.map_or(Ok(vec![]), GridParams::names)?;
        let mut columns: Vec<Field> = (parameters.iter())
            .map(|&name| Field::new(name, DataType::Float64, true))
            .collect();
        columns.extend(result_columns::<S::Data>().map(|(name, data_type)| Field::new(name, data_type, true)));
        let part = Mutex::new(create(columns.clone())?);
        let schema = Arc::new(Schema::new(columns));

        let failed = self.0.scan(system, calc, grid, execution, |_, point, result| {
            let parameter = |name: &&str| {
                let i = point.names.iter().position(|x| **x == **name)?;
                point.numbers[i].as_f64()
            };
            let mut row: Vec<ArrayRef> = (parameters.iter())
                .map(|name| Arc::new(Float64Array::from(vec![parameter(name)])) as _)
                .collect();
            match &result {
                Ok(data) => row.extend(data.row()),
                Err(_) => row.extend(S::Data::columns().iter().map(|(_, data_type)| new_null_array(data_type, 1))),
            }
            let error = result.err().map(|error| format!("{error:#}"));
            row.push(Arc::new(StringArray::from(vec![error])));

            let row = RecordBatch::try_new(Arc::clone(&schema), row)?;
            part.lock().expect("a thread panicked while writing").write(&row)?;

            Ok(())
        })?;

        let output = part.into_inner().expect("a thread panicked while writing").finish()?;

        Ok((output, failed))
    }
}

/// Returns the columns after those of the grid parameters.
fn result_columns<D: Record>() -> impl Iterator<Item = (&'static str, DataType)> {
    D::columns().into_iter().chain([(ERROR_COLUMN, DataType::Utf8)])
}

impl<P, S> Calc<P> for DatasetCalc<ProblemInputs<P>, S>
where
    P: Problem,
    S: SingleCalc<ProblemInputs<P>, Data: Record>,
{
    type Input = DatasetCalcInput<S::Input>;

    fn validate_input(&self, input: &Self::Input) -> Result<()> {
        let path = &input.save_filepath;
        if path.extension().is_some_and(|x| x == "jsonl") {
            bail!(
                "save_filepath {} names a file, but this calculation writes to a directory",
                path.display()
            );
        }
        if let Some(grid) = &input.grid {
            grid.names()?;
        }

        self.0.validate(input.grid.as_ref(), &input.calc)
    }

    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()> {
        let execution = input.execution(input.calc_parameters.parallelism);
        let DatasetCalcInput {
            save_filepath,
            calc,
            grid,
            parallelism: _,
        } = input.calc_parameters;
        let header = HashMap::from([
            ("input".into(), input.source.to_string()),
            ("worker".into(), execution.worker.to_string()),
            ("workers".into(), execution.workers.to_string()),
            ("code_version".into(), env!("CARGO_PKG_VERSION").into()),
            ("units".into(), "atomic".into()),
        ]);

        let system = P::system(input.basis_recipe, input.parameters);
        let (mut file, failed) = self.write_part(system, &calc, grid.as_ref(), execution, |columns| {
            Ok(create_part(&save_filepath, columns, header)?)
        })?;
        file.sync()
            .with_context(|| format!("could not write to {}", save_filepath.display()))?;
        println!("Successfully saved to {}", save_filepath.display());

        check_failed(failed)
    }
}

#[cfg(test)]
mod tests {
    use arrow_ipc::reader::StreamReader;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::Float64Type;
    use serde_json::json;

    use super::*;
    use crate::modifier::ModifierRecipe;
    use crate::toy::{
        ParamsInputs,
        default_toy,
    };

    #[derive(Clone, Deserialize, schemars::JsonSchema)]
    struct RootInput {
        x: f64,
        scale: f64,
    }

    struct Root(f64);

    impl Record for Root {
        fn columns() -> Vec<(&'static str, DataType)> {
            vec![("root", DataType::Float64)]
        }

        fn row(&self) -> Vec<ArrayRef> {
            vec![Arc::new(Float64Array::from(vec![self.0]))]
        }
    }

    /// Returns `scale √x`, an error for negative `x`.
    struct RootCalc;

    impl<I> SingleCalc<I> for RootCalc {
        type Input = RootInput;
        type Data = Root;

        fn calculate(&self, _: &mut System<I>, input: &mut RootInput) -> impl IntoIterator<Item = Result<Root>> {
            let RootInput { x, scale } = *input;

            [if x < 0.0 {
                Err(anyhow::anyhow!("negative x"))
            } else {
                Ok(Root(scale * x.sqrt()))
            }]
        }
    }

    fn registry() -> ModifierRegistry<ParamsInputs, RootInput> {
        ModifierRegistry::new()
            .with("x", ModifierRecipe::set_calc(|c: &mut RootInput, x: &f64| c.x = *x))
            .with("scale", ModifierRecipe::set_calc(|c: &mut RootInput, s: &f64| c.scale = *s))
    }

    /// A row as `[x, scale, root]` and the error.
    type Row = ([Option<f64>; 3], Option<String>);

    /// Returns the rows of the part written by `worker` of `workers`, sorted by the values, and the
    /// number of failed calculations.
    fn rows(grid: serde_json::Value, worker: usize, workers: usize) -> (Vec<Row>, usize) {
        let grid: Option<GridParams> = serde_json::from_value(grid).unwrap();
        let execution = Execution {
            parallelism: Parallelism::Rayon(2),
            worker,
            workers,
        };
        let (part, failed) = DatasetCalc::new(RootCalc, registry())
            .write_part(
                default_toy().system,
                &RootInput { x: 9.0, scale: 1.0 },
                grid.as_ref(),
                execution,
                |columns| Ok(PartWriter::new(Vec::new(), columns, HashMap::new())?),
            )
            .unwrap();

        let mut rows: Vec<Row> = StreamReader::try_new(part.as_slice(), None)
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                assert_eq!(row.num_rows(), 1);
                let values = ["x", "scale", "root"].map(|name| {
                    let column = row.column_by_name(name)?.as_primitive::<Float64Type>();
                    column.iter().next().unwrap()
                });
                let error = row["error"].as_string::<i32>().iter().next().unwrap();

                (values, error.map(Into::into))
            })
            .collect();
        rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        (rows, failed)
    }

    fn points(name: &str, values: &[f64]) -> serde_json::Value {
        json!({ "type": "points", "name": name, "values": values })
    }

    #[test]
    fn test_named_parameters_and_failed_points() {
        let grid = json!({ "type": "cartesian", "components": [points("scale", &[2.0]), points("x", &[-1.0, 4.0, 16.0])] });
        let failed_point = ([Some(-1.0), Some(2.0), None], Some("negative x".into()));
        let expected = [
            failed_point,
            ([Some(4.0), Some(2.0), Some(4.0)], None),
            ([Some(16.0), Some(2.0), Some(8.0)], None),
        ];
        assert_eq!(rows(grid.clone(), 0, 1), (expected.to_vec(), 1));

        // two workers write every point once
        let [(mut first, _), (second, _)] = [0, 1].map(|worker| rows(grid.clone(), worker, 2));
        assert_eq!((first.len(), second.len()), (2, 1));
        first.extend(second);
        first.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        assert_eq!(first, expected);
    }

    /// A parameter is null at the points that do not set it, and has no column if the grid does
    /// not.
    #[test]
    fn test_unset_parameters() {
        let grid = json!({ "type": "sum", "components": [points("x", &[4.0]), points("scale", &[2.0])] });
        let expected = [([None, Some(2.0), Some(6.0)], None), ([Some(4.0), None, Some(2.0)], None)];
        assert_eq!(rows(grid, 0, 1), (expected.to_vec(), 0));

        assert_eq!(
            rows(serde_json::Value::Null, 0, 1),
            (vec![([None, None, Some(3.0)], None)], 0)
        );
    }

    #[test]
    #[should_panic(expected = "modifier root has the name of a result column")]
    fn test_column_name_collision() {
        let recipe = ModifierRecipe::set_calc(|c: &mut RootInput, x: &f64| c.x = *x);
        DatasetCalc::new(RootCalc, registry().with("root", recipe));
    }
}
