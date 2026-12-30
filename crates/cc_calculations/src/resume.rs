//! The points of a dataset that a resumed run does not calculate again.

use std::collections::HashMap;
use std::io::{
    Read,
    Seek,
};
use std::path::Path;

use anyhow::{
    Context,
    Result,
};
use cc_dataset::arrow_array::Array;
use cc_dataset::arrow_array::cast::AsArray;
use cc_dataset::arrow_array::types::Float64Type;
use cc_dataset::arrow_schema::Field;
use cc_dataset::{
    DatasetError,
    PartReader,
    list_parts,
    open_part,
};
use serde_json::Value;

use crate::dependence::ERROR_COLUMN;

/// The relative difference below which two values of a parameter are the same, also in the Python
/// reader of datasets.
const PARAMETER_TOLERANCE: f64 = 1e-10;

/// The calculation parameters that do not change the result of a point.
const IGNORED_INPUTS: [&str; 3] = ["save_filepath", "grid", "parallelism"];

/// Points with at least one result, as the values of the grid parameters, `None` for those that the
/// point does not set.
#[derive(Default)]
pub(crate) struct CalculatedPoints(pub(crate) Vec<Vec<Option<f64>>>);

impl CalculatedPoints {
    /// Reads the points of the dataset in the directory `dir`, none if it does not exist.
    ///
    /// `header` and `columns` are those of the run to be resumed, with `parameters` columns of grid
    /// parameters at the start. Parts with other columns or with another input, apart from
    /// `IGNORED_INPUTS`, are skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if a part cannot be read or has another format version.
    pub(crate) fn read(dir: &Path, header: &HashMap<String, String>, columns: &[Field], parameters: usize) -> Result<Self> {
        let mut points = Self::default();
        for path in list_parts(dir).with_context(|| format!("could not read {}", dir.display()))? {
            let added = match open_part(&path) {
                Ok(part) => points.add(part, header, columns, parameters),
                // the run was stopped before its first point
                Err(DatasetError::IncompleteHeader(_)) => Ok(()),
                Err(error) => Err(error.into()),
            };
            added.with_context(|| format!("could not resume from {}", path.display()))?;
        }

        Ok(points)
    }

    /// Adds the points of `part`, see [`read`](Self::read).
    fn add<R: Read + Seek>(
        &mut self,
        part: PartReader<R>,
        header: &HashMap<String, String>,
        columns: &[Field],
        parameters: usize,
    ) -> Result<()> {
        let same_columns = part.columns().iter().map(AsRef::as_ref).eq(columns);
        if !same_columns || compared_input(&part.header()["input"])? != compared_input(&header["input"])? {
            return Ok(());
        }
        if part.header().get("code_version") != header.get("code_version") {
            eprintln!("warning: resuming from results of another version of the program");
        }

        for rows in part {
            let rows = rows?;
            let errors = &rows[ERROR_COLUMN];
            for i in (0..rows.num_rows()).filter(|&i| errors.is_null(i)) {
                let values = rows.columns()[..parameters].iter().map(|column| {
                    let column = column.as_primitive::<Float64Type>();
                    column.is_valid(i).then(|| column.value(i))
                });
                self.0.push(values.collect());
            }
        }

        Ok(())
    }

    /// Returns whether `point` is one of the points, up to rounding of its values.
    pub(crate) fn contains(&self, point: &[Option<f64>]) -> bool {
        let same = |a: &Option<f64>, b: &Option<f64>| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs() <= PARAMETER_TOLERANCE * a.abs().max(b.abs()),
            (a, b) => a == b,
        };

        self.0.iter().any(|x| x.iter().zip(point).all(|(a, b)| same(a, b)))
    }
}

/// Returns the problem input of a header without the `IGNORED_INPUTS`.
fn compared_input(input: &str) -> Result<Value> {
    let mut input: Value = serde_json::from_str(input).context("invalid input in the header")?;
    if let Some(parameters) = input["calculation_parameters"].as_object_mut() {
        parameters.retain(|name, _| !IGNORED_INPUTS.contains(&name.as_str()));
    }

    Ok(input)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Arc;

    use cc_dataset::PartWriter;
    use cc_dataset::arrow_array::RecordBatch;
    use cc_dataset::arrow_schema::Schema;
    use serde_json::json;

    use super::*;
    use crate::record::ColumnValue;

    /// Two grid parameters, a result and the error.
    fn columns() -> Vec<Field> {
        vec![
            f64::field("x"),
            f64::field("y"),
            f64::field("energy"),
            String::field(ERROR_COLUMN),
        ]
    }

    fn header(energy: f64, save_filepath: &str) -> HashMap<String, String> {
        let input = json!({
            "parameters": { "mass": 0.1 },
            "calculation_parameters": { "energy": energy, "save_filepath": save_filepath, "grid": save_filepath },
        });

        HashMap::from([("input".into(), input.to_string())])
    }

    type Row = ([Option<f64>; 2], Option<f64>, Option<&'static str>);

    /// Returns the points added from an interrupted part with `rows`, for a run with the input
    /// `header(1.0, "b")` and `columns`.
    fn points(rows: &[Row], part_header: HashMap<String, String>, columns: &[Field]) -> CalculatedPoints {
        let schema = Arc::new(Schema::new(self::columns()));
        let mut part = PartWriter::new(Vec::new(), self::columns(), part_header).unwrap();
        for ([x, y], energy, error) in rows {
            let row = vec![x.to_row(), y.to_row(), energy.to_row(), error.map(String::from).to_row()];
            part.write(&RecordBatch::try_new(schema.clone(), row).unwrap()).unwrap();
        }
        let mut part = part.finish().unwrap();
        part.truncate(part.len() - 8);

        let mut points = CalculatedPoints::default();
        let part = PartReader::new(Cursor::new(part)).unwrap();
        points.add(part, &header(1.0, "b"), columns, 2).unwrap();

        points
    }

    #[test]
    fn test_points_with_results() {
        let rows = [
            ([Some(1.0), Some(0.0)], Some(-1.0), None),
            // failed after the first result
            ([Some(2.0), Some(0.0)], Some(-2.0), None),
            ([Some(2.0), Some(0.0)], None, Some("failed")),
            ([Some(3.0), Some(0.0)], None, Some("failed")),
            // nothing was found
            ([Some(4.0), None], None, None),
        ];
        let points = points(&rows, header(1.0, "a"), &columns());

        assert!(points.contains(&[Some(1.0), Some(0.0)]));
        assert!(points.contains(&[Some(2.0), Some(0.0)]));
        assert!(!points.contains(&[Some(3.0), Some(0.0)]));
        assert!(points.contains(&[Some(4.0), None]));
        assert!(!points.contains(&[Some(4.0), Some(0.0)]));
        assert!(!points.contains(&[Some(1.0), Some(1e-300)]));
        assert!(!points.contains(&[Some(1.0), None]));

        assert!(points.contains(&[Some(1.0 + 1e-11), Some(0.0)]));
        assert!(!points.contains(&[Some(1.0 + 1e-9), Some(0.0)]));
    }

    #[test]
    fn test_other_calculations() {
        let rows = [([Some(1.0), Some(2.0)], Some(-1.0), None)];
        let point = [Some(1.0), Some(2.0)];

        assert!(points(&rows, header(1.0, "a"), &columns()).contains(&point));
        assert!(!points(&rows, header(2.0, "a"), &columns()).contains(&point));

        let mut other_columns = columns();
        other_columns[1] = f64::field("z");
        assert!(!points(&rows, header(1.0, "a"), &other_columns).contains(&point));
    }
}
