use std::sync::Arc;

use arrow_array::{
    ArrayRef,
    ListArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{
    DataType,
    Field,
};

/// Returns the type of a column with a list of `item` values, none of them null, in every row.
pub fn list_type(item: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(item, false)))
}

/// Returns a single row of a column of type [`list_type`], the list of all `values`.
///
/// # Panics
///
/// Panics if `values` contains nulls.
pub fn list_row(values: ArrayRef) -> ArrayRef {
    let length = values.len();

    list_rows(values, [Some(length)])
}

/// Returns rows of a column of type [`list_type`], lists of the given `lengths` of consecutive
/// `values`, null for the length `None`.
///
/// # Panics
///
/// Panics if `values` contains nulls or fewer elements than all lists together.
pub fn list_rows(values: ArrayRef, lengths: impl IntoIterator<Item = Option<usize>>) -> ArrayRef {
    let item = Arc::new(Field::new_list_field(values.data_type().clone(), false));

    let lengths: Vec<_> = lengths.into_iter().collect();
    let offsets = OffsetBuffer::from_lengths(lengths.iter().map(|x| x.unwrap_or(0)));
    let valid = lengths.iter().map(Option::is_some).collect();

    Arc::new(ListArray::new(item, offsets, values, Some(valid)))
}
