//! Results of calculations as rows of a dataset ([`cc_dataset`]).

use std::collections::HashMap;
use std::sync::Arc;

// the derived code refers to it
pub use cc_dataset;
use cc_dataset::arrow_array::{
    ArrayRef,
    BooleanArray,
    FixedSizeListArray,
    Float64Array,
    Int32Array,
    StringArray,
    StructArray,
    UInt32Array,
    UInt64Array,
    new_null_array,
};
use cc_dataset::arrow_schema::{
    DataType,
    Field,
    Fields,
};
use cc_dataset::{
    list_rows,
    list_type,
};
pub use cc_derive::Record;
use coupled_chan::bound::WaveFunction;
use hilbert_space::faer::{
    MatRef,
    c64,
};
use unit_systems::quantities::PhysQuantity;
use unit_systems::quantities::phys_quantities::Length;

/// A result that is one row of a dataset.
///
/// It can be derived for a struct with named fields: every field is a column. The implementation
/// can also be written by hand, e.g. if the columns are calculated from the fields. `None` of an
/// `Option<T>` with a record `T` is a row of nulls.
///
/// # Derive
///
/// The types of the fields have to implement [`ColumnValue`]. A field marked with
/// `#[record(quantity = Energy)]` is saved with its quantity ([`with_quantity`]); a field marked
/// with `#[record(flatten)]` is itself a record, whose columns are added.
///
/// # Examples
///
/// ```
/// use cc_calculations::Record;
/// use cc_calculations::record::Tensor;
/// use unit_systems::quantities::phys_quantities::Energy;
///
/// #[derive(Record)]
/// struct Overlaps {
///     #[record(quantity = Energy)]
///     energy: Option<f64>,
///     overlaps: Tensor<f64, 2>,
/// }
///
/// #[derive(Record)]
/// struct State {
///     nodes: u64,
///     #[record(flatten)]
///     overlaps: Option<Overlaps>,
/// }
///
/// let columns = State::columns();
/// let names: Vec<_> = columns.iter().map(|x| x.name().as_str()).collect();
/// assert_eq!(names, ["nodes", "energy", "overlaps"]);
/// ```
pub trait Record {
    /// Returns the columns with their names and types, all of them nullable.
    fn columns() -> Vec<Field>;

    /// Returns the values of the [`columns`](Self::columns), each an array of length 1.
    fn row(&self) -> Vec<ArrayRef>;
}

impl<T: Record> Record for Option<T> {
    fn columns() -> Vec<Field> {
        T::columns()
    }

    fn row(&self) -> Vec<ArrayRef> {
        match self {
            Some(record) => record.row(),
            None => (T::columns().iter()).map(|x| new_null_array(x.data_type(), 1)).collect(),
        }
    }
}

/// The distances (`distances`) and the values (`wave_function`) with the indices of the distance
/// and the channel. The values between the distances are given by the interpolating spline, whose
/// degree is in the metadata of `wave_function` ([`SPLINE_DEGREE_KEY`]).
impl Record for WaveFunction<Vec<f64>> {
    fn columns() -> Vec<Field> {
        vec![
            with_quantity(Vec::<f64>::field("distances"), Length),
            Tensor::<f64, 2>::field("wave_function").with_metadata(HashMap::from([(
                SPLINE_DEGREE_KEY.to_string(),
                Self::SPLINE_DEGREE.to_string(),
            )])),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let channels = self.values.first().map_or(0, Vec::len);
        let values = Tensor::new(self.values.concat(), [self.values.len(), channels]);

        vec![self.distances.to_row(), values.to_row()]
    }
}

/// The columns of a wave function in many channels, with the only channel 0.
impl Record for WaveFunction<f64> {
    fn columns() -> Vec<Field> {
        WaveFunction::<Vec<f64>>::columns()
    }

    fn row(&self) -> Vec<ArrayRef> {
        let values = Tensor::new(self.values.clone(), [self.values.len(), 1]);

        vec![self.distances.to_row(), values.to_row()]
    }
}

/// The key of the metadata of a column of sampled functions with the degree of the splines that
/// interpolate them.
pub const SPLINE_DEGREE_KEY: &str = "spline_degree";

/// The key of the metadata of a column with the name of its quantity, see [`with_quantity`].
pub const QUANTITY_KEY: &str = "quantity";

/// Returns the column `field` marked as values of `Q`, in atomic units.
///
/// The mark is the name of the type `Q` in the metadata of the column. Readers use it to convert
/// the values and to name their unit.
pub fn with_quantity<Q: PhysQuantity>(field: Field, quantity: Q) -> Field {
    with_quantity_name(field, format!("{quantity:?}"))
}

/// Returns the column `field` marked with the name of a quantity, see [`with_quantity`].
pub(crate) fn with_quantity_name(field: Field, quantity: String) -> Field {
    field.with_metadata(HashMap::from([(QUANTITY_KEY.to_string(), quantity)]))
}

/// A type whose values can be stored in a column of a dataset.
///
/// The type of the column describes the values completely, so that a reader does not have to know
/// the calculation:
///
/// - numbers and strings are columns of these types;
/// - a complex number is a structure of `re` and `im`;
/// - `Vec<T>` is a list of `T`, which cannot be optional;
/// - a [`Tensor`] is a structure of `data`, the list of its elements row by row, and `shape`, a
///   list of its dimensions;
/// - `Option<T>` is a column of `T` with nulls.
pub trait ColumnValue: Sized {
    /// Returns the type of the column.
    fn data_type() -> DataType;

    /// Returns a column with `values`, null for `None`.
    fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef
    where
        Self: 'a;

    /// Returns the nullable column `name`.
    fn field(name: &str) -> Field {
        Field::new(name, Self::data_type(), true)
    }

    /// Returns a column with this value only.
    fn to_row(&self) -> ArrayRef {
        Self::array([Some(self)])
    }
}

macro_rules! number_column {
    ($($t:ty, $data_type:ident, $array:ident;)*) => {$(
        impl ColumnValue for $t {
            fn data_type() -> DataType {
                DataType::$data_type
            }

            fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef {
                Arc::new($array::from_iter(values.into_iter().map(Option::<&Self>::copied)))
            }
        }
    )*};
}

number_column! {
    f64, Float64, Float64Array;
    u32, UInt32, UInt32Array;
    u64, UInt64, UInt64Array;
    bool, Boolean, BooleanArray;
}

macro_rules! string_column {
    ($($t:ty),*) => {$(
        impl ColumnValue for $t {
            fn data_type() -> DataType {
                DataType::Utf8
            }

            fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef {
                Arc::new(StringArray::from_iter(values))
            }
        }
    )*};
}

string_column!(String, Box<str>);

/// Returns the fields of a structure with the given names and types, none of them nullable.
fn struct_fields(fields: [(&str, DataType); 2]) -> Fields {
    fields
        .map(|(name, data_type)| Field::new(name, data_type, false))
        .to_vec()
        .into()
}

impl ColumnValue for c64 {
    fn data_type() -> DataType {
        DataType::Struct(struct_fields([("re", DataType::Float64), ("im", DataType::Float64)]))
    }

    fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef {
        let DataType::Struct(fields) = Self::data_type() else {
            unreachable!()
        };
        let values: Vec<_> = values.into_iter().collect();
        let part = |part: fn(&c64) -> f64| {
            Arc::new(Float64Array::from_iter_values(values.iter().map(|x| x.map_or(0.0, part)))) as ArrayRef
        };
        let valid = values.iter().map(Option::is_some).collect();

        Arc::new(StructArray::new(fields, vec![part(|x| x.re), part(|x| x.im)], Some(valid)))
    }
}

impl<T: ColumnValue> ColumnValue for Option<T> {
    fn data_type() -> DataType {
        T::data_type()
    }

    fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef
    where
        Self: 'a,
    {
        T::array(values.into_iter().map(|x| x.and_then(Option::as_ref)))
    }
}

impl<T: ColumnValue> ColumnValue for Vec<T> {
    fn data_type() -> DataType {
        list_type(T::data_type())
    }

    fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef
    where
        Self: 'a,
    {
        let values: Vec<_> = values.into_iter().collect();

        list_rows(
            T::array(values.iter().copied().flatten().flatten().map(Some)),
            values.iter().map(|x| x.map(Vec::len)),
        )
    }
}

/// An array with `N` dimensions, whose sizes can differ between the rows of a dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor<T, const N: usize> {
    values: Vec<T>,
    shape: [usize; N],
}

impl<T, const N: usize> Tensor<T, N> {
    /// Creates an array with the dimensions `shape` from its elements, ordered such that the last
    /// index changes first (for a matrix, row by row).
    ///
    /// # Panics
    ///
    /// Panics if the number of `values` is not the product of `shape`.
    pub fn new(values: Vec<T>, shape: [usize; N]) -> Self {
        assert_eq!(
            values.len(),
            shape.iter().product::<usize>(),
            "number of elements of a tensor of shape {shape:?}"
        );

        Self { values, shape }
    }
}

impl<T: Copy> From<MatRef<'_, T>> for Tensor<T, 2> {
    fn from(mat: MatRef<T>) -> Self {
        let values = mat.row_iter().flat_map(|row| row.iter().copied()).collect();

        Self::new(values, [mat.nrows(), mat.ncols()])
    }
}

impl<T: ColumnValue, const N: usize> ColumnValue for Tensor<T, N> {
    fn data_type() -> DataType {
        let shape = DataType::FixedSizeList(Arc::new(Field::new_list_field(DataType::Int32, false)), N as i32);

        DataType::Struct(struct_fields([("data", Vec::<T>::data_type()), ("shape", shape)]))
    }

    fn array<'a>(values: impl IntoIterator<Item = Option<&'a Self>>) -> ArrayRef
    where
        Self: 'a,
    {
        let DataType::Struct(fields) = Self::data_type() else {
            unreachable!()
        };
        let tensors: Vec<_> = values.into_iter().collect();

        // the fields of a null row are not nullable, so it has an empty array there
        let data = list_rows(
            T::array(tensors.iter().flatten().flat_map(|x| &x.values).map(Some)),
            tensors.iter().map(|x| Some(x.map_or(0, |x| x.values.len()))),
        );
        let sizes = tensors.iter().flat_map(|x| x.map_or([0; N], |x| x.shape));
        let sizes = Int32Array::from_iter_values(sizes.map(|x| i32::try_from(x).expect("dimension fits in i32")));
        let item = Arc::new(Field::new_list_field(DataType::Int32, false));
        let shape = FixedSizeListArray::new(item, N as i32, Arc::new(sizes), None);
        let valid = tensors.iter().map(Option::is_some).collect();

        Arc::new(StructArray::new(fields, vec![data, Arc::new(shape)], Some(valid)))
    }
}

#[cfg(test)]
pub(crate) mod test_utils {
    use cc_dataset::arrow_array::RecordBatch;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::{
        Float64Type,
        Int32Type,
    };
    use cc_dataset::arrow_schema::Schema;

    use super::*;

    /// Returns the row of `data` with the types given by its columns.
    pub(crate) fn record_batch<D: Record>(data: &D) -> RecordBatch {
        RecordBatch::try_new(Arc::new(Schema::new(D::columns())), data.row()).unwrap()
    }

    /// Returns the numbers in the list column `name` of a batch with one row.
    pub(crate) fn list(row: &RecordBatch, name: &str) -> Vec<f64> {
        floats(&row[name].as_list::<i32>().value(0))
    }

    /// Returns the elements and the shape in the column `name` of real tensors of a batch with one
    /// row.
    pub(crate) fn tensor(row: &RecordBatch, name: &str) -> (Vec<f64>, Vec<i32>) {
        let (data, shape) = data_and_shape(row, name);

        (floats(&data), shape)
    }

    /// Returns the elements, as `[re, im]`, and the shape in the column `name` of complex tensors
    /// of a batch with one row.
    pub(crate) fn complex_tensor(row: &RecordBatch, name: &str) -> (Vec<[f64; 2]>, Vec<i32>) {
        let (data, shape) = data_and_shape(row, name);

        (complex(&data), shape)
    }

    /// Returns the values of a column of complex numbers as `[re, im]`.
    pub(crate) fn complex(column: &ArrayRef) -> Vec<[f64; 2]> {
        let parts = column.as_struct();

        (floats(&parts["re"]).into_iter().zip(floats(&parts["im"])))
            .map(|(re, im)| [re, im])
            .collect()
    }

    fn data_and_shape(row: &RecordBatch, name: &str) -> (ArrayRef, Vec<i32>) {
        let column = row[name].as_struct();
        let shape = column["shape"].as_fixed_size_list().value(0);

        (
            column["data"].as_list::<i32>().value(0),
            shape.as_primitive::<Int32Type>().values().to_vec(),
        )
    }

    fn floats(column: &ArrayRef) -> Vec<f64> {
        column.as_primitive::<Float64Type>().values().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use cc_dataset::PartWriter;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::{
        Array,
        RecordBatch,
    };
    use cc_dataset::arrow_schema::Schema;
    use hilbert_space::faer::Mat;
    use unit_systems::quantities::phys_quantities::Energy;

    use super::test_utils::{
        complex_tensor,
        list,
        record_batch,
        tensor,
    };
    use super::*;

    #[derive(Record)]
    struct Inner<T: ColumnValue> {
        #[record(quantity = Energy)]
        energies: Vec<T>,
        r#type: u32,
    }

    #[derive(Record)]
    struct Outer {
        size: u64,
        #[record(flatten)]
        inner: Option<Inner<f64>>,
        name: Option<String>,
    }

    /// A flattened generic record: names, order, quantities, values and nulls.
    #[test]
    fn test_derive() {
        let mut outer = Outer {
            size: 2,
            inner: Some(Inner {
                energies: vec![1.0, 2.0],
                r#type: 3,
            }),
            name: None,
        };
        let columns = Outer::columns();
        let names: Vec<_> = columns.iter().map(|x| x.name().as_str()).collect();
        assert_eq!(names, ["size", "energies", "type", "name"]);
        assert_eq!(columns[1].metadata()[QUANTITY_KEY], "Energy");
        assert!(columns[2].metadata().is_empty());

        let row = record_batch(&outer);
        assert_eq!(list(&row, "energies"), [1.0, 2.0]);
        let nulls = |row: &RecordBatch| row.columns().iter().map(|x| x.is_null(0)).collect::<Vec<_>>();
        assert_eq!(nulls(&row), [false, false, false, true]);

        outer.inner = None;
        assert_eq!(nulls(&record_batch(&outer)), [false, true, true, true]);
    }

    /// Writes one row for each of `rows` to a part and reads them back.
    fn round_trip(field: Field, rows: Vec<ArrayRef>) -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![field]));
        let mut part = PartWriter::new(
            Vec::new(),
            schema.fields().iter().map(|x| (**x).clone()).collect(),
            Default::default(),
        )
        .unwrap();
        for row in rows {
            part.write(&RecordBatch::try_new(Arc::clone(&schema), vec![row]).unwrap())
                .unwrap();
        }

        let part = part.finish().unwrap();
        let reader = arrow_ipc::reader::StreamReader::try_new(part.as_slice(), None).unwrap();
        reader.map(Result::unwrap).collect()
    }

    /// Tensors of different shapes in one column, a missing one and the null of a failed
    /// calculation.
    #[test]
    fn test_tensors() {
        type Column = Option<Tensor<f64, 2>>;
        let mat = Mat::from_fn(2, 3, |i, j| (10 * i + j) as f64);
        let rows = [Some(mat.as_ref().into()), Some(Tensor::new(vec![], [0, 4])), None];
        let mut rows: Vec<_> = rows.iter().map(Column::to_row).collect();
        rows.push(new_null_array(&Column::data_type(), 1));

        let batches = round_trip(Column::field("x"), rows);
        assert_eq!(tensor(&batches[0], "x"), (vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0], vec![2, 3]));
        assert_eq!(tensor(&batches[1], "x"), (vec![], vec![0, 4]));
        assert_eq!(
            batches.iter().map(|x| x["x"].is_null(0)).collect::<Vec<_>>(),
            [false, false, true, true]
        );
    }

    #[test]
    fn test_complex_tensor() {
        let mat = Mat::from_fn(2, 2, |i, j| c64::new(i as f64, j as f64));
        let row = Tensor::<c64, 2>::from(mat.as_ref()).to_row();

        let batches = round_trip(Tensor::<c64, 2>::field("x"), vec![row]);
        let expected = vec![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        assert_eq!(complex_tensor(&batches[0], "x"), (expected, vec![2, 2]));
    }

    /// Several values in one column, with nulls, as for the items of nested lists.
    #[test]
    fn test_nested_lists() {
        let rows = vec![vec!["a".to_string(), "b".into()], vec![], vec!["c".into()]];
        let nested = rows.to_row();
        let nested = nested.as_list::<i32>().value(0);
        let lists: Vec<Vec<_>> = (nested.as_list::<i32>().iter().flatten())
            .map(|x| x.as_string::<i32>().iter().map(|x| x.unwrap().to_string()).collect())
            .collect();
        assert_eq!(lists, rows);

        let optional = Vec::<u32>::array([None, Some(&vec![1, 2])]);
        assert_eq!(optional.as_list::<i32>().value_length(1), 2);
        assert!(optional.is_null(0) && optional.is_valid(1));
    }

    #[test]
    fn test_quantity() {
        let field = with_quantity(f64::field("x"), Energy);
        assert_eq!(field.metadata()[QUANTITY_KEY], "Energy");
    }

    #[test]
    #[should_panic(expected = "number of elements of a tensor of shape [2, 2]")]
    fn test_wrong_shape() {
        Tensor::new(vec![1.0; 3], [2, 2]);
    }
}
