//! Results of calculations as rows of a dataset ([`cc_dataset`]).

use std::sync::Arc;

use cc_dataset::arrow_array::{
    ArrayRef,
    Float64Array,
    new_null_array,
};
use cc_dataset::arrow_schema::DataType;
use cc_dataset::{
    list_row,
    list_type,
};

/// A result that is one row of a dataset.
pub trait Record {
    /// Returns the names and types of the columns.
    fn columns() -> Vec<(&'static str, DataType)>;

    /// Returns the values of the [`columns`](Self::columns), each an array of length 1.
    fn row(&self) -> Vec<ArrayRef>;
}

/// Returns a row of a column of `Float64` numbers.
pub fn float_row(value: impl Into<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from(vec![value.into()]))
}

/// Returns a row of a column of type `list_type(DataType::Float64)`.
pub fn float_list_row(values: Option<impl IntoIterator<Item = f64>>) -> ArrayRef {
    match values {
        Some(values) => list_row(Arc::new(Float64Array::from_iter_values(values))),
        None => new_null_array(&list_type(DataType::Float64), 1),
    }
}

#[cfg(test)]
pub(crate) mod test_utils {
    use cc_dataset::arrow_array::RecordBatch;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::Float64Type;
    use cc_dataset::arrow_schema::{
        Field,
        Schema,
    };

    use super::*;

    /// Returns the row of `data` with the types given by its columns.
    pub(crate) fn record_batch<D: Record>(data: &D) -> RecordBatch {
        let columns: Vec<_> = (D::columns().into_iter())
            .map(|(name, data_type)| Field::new(name, data_type, true))
            .collect();

        RecordBatch::try_new(Arc::new(Schema::new(columns)), data.row()).unwrap()
    }

    /// Returns the numbers in the list column `name` of a batch with one row.
    pub(crate) fn list(row: &RecordBatch, name: &str) -> Vec<f64> {
        row[name]
            .as_list::<i32>()
            .value(0)
            .as_primitive::<Float64Type>()
            .values()
            .to_vec()
    }
}
