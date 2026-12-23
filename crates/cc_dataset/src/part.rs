use std::collections::HashMap;
use std::fs::{
    File,
    create_dir_all,
    read_dir,
};
use std::hash::{
    BuildHasher,
    RandomState,
};
use std::io::{
    self,
    BufWriter,
    Write,
};
use std::path::{
    Path,
    PathBuf,
};
use std::time::{
    SystemTime,
    UNIX_EPOCH,
};

use arrow_array::RecordBatch;
use arrow_array::temporal_conversions::timestamp_s_to_datetime;
use arrow_ipc::MetadataVersion;
use arrow_ipc::writer::{
    IpcWriteOptions,
    StreamWriter,
};
use arrow_schema::{
    ArrowError,
    Field,
    Schema,
};

use crate::SyncedFile;

/// The version of the layout of a part, written to its header as `format_version`.
pub const FORMAT_VERSION: u32 = 1;

/// The file extension of parts.
pub const PART_EXTENSION: &str = "arrows";

/// The error type for creating and writing parts of a dataset.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DatasetError {
    /// The directory of the dataset or the file of the part could not be created.
    #[error("could not create {}", path.display())]
    Create {
        /// The directory or file.
        path: PathBuf,
        source: io::Error,
    },

    /// The header or the rows could not be written.
    #[error("could not write a part of a dataset")]
    Write(#[from] ArrowError),
}

/// Creates a new part of the dataset in the directory `dir`, which is created if it does not
/// exist.
///
/// The file is named `<date>-<time>-<random number>.arrows` after its creation in UTC, for example
/// `20261223-164752-d617854deb01f6a4.arrows`, so that names are sorted by time. The random number
/// keeps the names of parts created at the same time by different processes apart. An existing file
/// is never opened. Rows are forced to disk as described for [`SyncedFile`]; call its
/// [`sync`](SyncedFile::sync) after [`PartWriter::finish`] to include the last ones.
///
/// See [`PartWriter::new`] for `columns` and `header`.
///
/// # Errors
///
/// Returns an error if the directory or the file cannot be created or written to.
pub fn create_part(
    dir: &Path,
    columns: Vec<Field>,
    header: HashMap<String, String>,
) -> Result<PartWriter<SyncedFile>, DatasetError> {
    let create_error = |path: &Path| {
        let path = path.to_owned();
        |source| DatasetError::Create { path, source }
    };
    create_dir_all(dir).map_err(create_error(dir))?;

    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |x| x.as_secs() as i64);
    // the hasher is seeded with random numbers of the operating system
    let random = RandomState::new().hash_one(std::process::id());
    let path = dir.join(part_name(seconds, random));
    let file = File::create_new(&path).map_err(create_error(&path))?;

    PartWriter::new(SyncedFile::new(file), columns, header)
}

/// Returns the name of a part created at `seconds` since the Unix epoch.
fn part_name(seconds: i64, random: u64) -> String {
    let time = timestamp_s_to_datetime(seconds).expect("the clock is set to a year with 4 digits");

    format!("{}-{random:016x}.{PART_EXTENSION}", time.format("%Y%m%d-%H%M%S"))
}

/// Returns the paths of the parts in the directory `dir`, in arbitrary order; none if it does not
/// exist.
///
/// # Errors
///
/// Returns an error if the directory cannot be read.
pub fn list_parts(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let entries = match read_dir(dir) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let paths = entries.map(|entry| Ok(entry?.path())).collect::<io::Result<Vec<_>>>()?;

    Ok(paths
        .into_iter()
        .filter(|path| path.extension().is_some_and(|x| x == PART_EXTENSION))
        .collect())
}

/// A writer of one part of a dataset to the output `W`.
pub struct PartWriter<W: Write> {
    schema: Schema,
    stream: StreamWriter<BufWriter<W>>,
}

impl<W: Write> PartWriter<W> {
    /// Creates a writer of rows with the given `columns` and writes the `header`, to which
    /// `format_version` ([`FORMAT_VERSION`]) is added.
    ///
    /// # Errors
    ///
    /// Returns an error if writing to `output` fails.
    pub fn new(output: W, columns: Vec<Field>, mut header: HashMap<String, String>) -> Result<Self, DatasetError> {
        header.insert("format_version".into(), FORMAT_VERSION.to_string());
        let schema = Schema::new_with_metadata(columns, header);

        // The default alignment of 64 bytes pads every buffer of a batch, which for batches of a
        // single row can take more space than the data.
        let options = IpcWriteOptions::try_new(8, false, MetadataVersion::V5)?;
        let mut stream = StreamWriter::try_new_with_options(BufWriter::new(output), &schema, options)?;
        stream.flush()?;

        Ok(Self { schema, stream })
    }

    /// Writes `rows` and passes them on to the operating system, so that they are kept if the
    /// process is killed later.
    ///
    /// # Errors
    ///
    /// Returns an error if the columns of `rows` differ from those of the part or writing fails.
    /// After a failed write the part may end with incomplete rows, and nothing more should be
    /// written to it.
    pub fn write(&mut self, rows: &RecordBatch) -> Result<(), DatasetError> {
        if rows.schema_ref().fields() != self.schema.fields() {
            return Err(ArrowError::SchemaError(format!(
                "columns of the rows {:?} differ from those of the part {:?}",
                rows.schema_ref().fields(),
                self.schema.fields()
            ))
            .into());
        }

        self.stream.write(rows)?;
        self.stream.flush()?;

        Ok(())
    }

    /// Marks the end of the part and returns the output.
    ///
    /// A part without the mark is still readable; the mark tells that its writer was not
    /// interrupted.
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub fn finish(self) -> Result<W, DatasetError> {
        let output = self.stream.into_inner()?;

        output.into_inner().map_err(|e| ArrowError::from(e.into_error()).into())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef,
        Float64Array,
        UInt32Array,
    };
    use arrow_ipc::reader::StreamReader;
    use arrow_schema::DataType;

    use super::*;

    fn columns() -> Vec<Field> {
        vec![
            Field::new("magnetic_field", DataType::Float64, false),
            Field::new("l_max", DataType::UInt32, false),
        ]
    }

    /// Returns a row whose field is not exactly representable in decimal.
    fn row(i: u32) -> RecordBatch {
        let field = Arc::new(Float64Array::from(vec![f64::from(i) / 3.0])) as ArrayRef;
        let l_max = Arc::new(UInt32Array::from(vec![i])) as ArrayRef;

        RecordBatch::try_new(Arc::new(Schema::new(columns())), vec![field, l_max]).unwrap()
    }

    fn header() -> HashMap<String, String> {
        HashMap::from([("input".into(), r#"{"entrance": 0}"#.into())])
    }

    /// Returns the columns of a batch without the schema, whose header the written rows lack.
    fn read(part: &[u8]) -> Vec<Result<Vec<ArrayRef>, ArrowError>> {
        StreamReader::try_new(part, None)
            .unwrap()
            .map(|batch| batch.map(|x| x.columns().to_vec()))
            .collect()
    }

    #[test]
    fn test_round_trip() {
        let mut writer = PartWriter::new(Vec::new(), columns(), header()).unwrap();
        for i in 0..3 {
            writer.write(&row(i)).unwrap();
        }
        let part = writer.finish().unwrap();

        let schema = StreamReader::try_new(part.as_slice(), None).unwrap().schema();
        assert_eq!(schema.metadata()["input"], r#"{"entrance": 0}"#);
        assert_eq!(schema.metadata()["format_version"], FORMAT_VERSION.to_string());

        let rows: Vec<_> = read(&part).into_iter().map(Result::unwrap).collect();
        let expected: Vec<_> = (0..3).map(|i| row(i).columns().to_vec()).collect();
        assert_eq!(rows, expected);
    }

    #[test]
    fn test_part_name() {
        // times from `date -u -d @<seconds>`
        assert_eq!(part_name(1798044472, 0xd617), "20261223-164752-000000000000d617.arrows");
        assert_eq!(part_name(1835395199, 0), "20280228-235959-0000000000000000.arrows");
        assert_eq!(part_name(0, u64::MAX), "19700101-000000-ffffffffffffffff.arrows");
    }

    #[test]
    fn test_interrupted() {
        let mut writer = PartWriter::new(Vec::new(), columns(), header()).unwrap();
        let mut ends = vec![];
        for i in 0..3 {
            writer.write(&row(i)).unwrap();
            // the output has the row without `finish`
            ends.push(writer.stream.get_ref().get_ref().len());
        }
        let part = writer.finish().unwrap();

        // cut anywhere from the end of the second row to just before the end of the third
        for cut in ends[1]..ends[2] {
            let rows: Vec<_> = read(&part[..cut]).into_iter().map_while(Result::ok).collect();
            let expected: Vec<_> = (0..2).map(|i| row(i).columns().to_vec()).collect();
            assert_eq!(rows, expected, "cut at {cut} of {}", ends[2]);
        }
    }

    #[test]
    fn test_different_columns() {
        let mut writer = PartWriter::new(Vec::new(), columns()[..1].to_vec(), header()).unwrap();

        assert!(matches!(writer.write(&row(0)), Err(DatasetError::Write(_))));
    }
}
