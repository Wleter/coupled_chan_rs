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
    BufReader,
    BufWriter,
    Read,
    Seek,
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
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::{
    IpcWriteOptions,
    StreamWriter,
};
use arrow_schema::{
    ArrowError,
    Field,
    Fields,
    Metadata,
    Schema,
    SchemaRef,
};

use crate::SyncedFile;

/// The version of the layout of a part, written to its header as `format_version`.
pub const FORMAT_VERSION: u32 = 2;

/// The file extension of parts.
pub const PART_EXTENSION: &str = "arrows";

/// The number of bytes of the mark at the end of a finished part.
const END_MARK_LENGTH: u64 = 8;

/// The error type for creating, writing and reading parts of a dataset.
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

    /// The file of the part could not be opened.
    #[error("could not open {}", path.display())]
    Open {
        /// The file.
        path: PathBuf,
        source: io::Error,
    },

    /// The part has no complete header, e.g. because its writer was interrupted at the start. It
    /// has no rows.
    #[error("a part of a dataset has no complete header")]
    IncompleteHeader(#[source] ArrowError),

    /// The part has another version of the layout than [`FORMAT_VERSION`], `None` if it has none.
    #[error("a part of a dataset has format version {}, expected {FORMAT_VERSION}", .0.as_deref().unwrap_or("none"))]
    Version(Option<String>),

    /// The header or the rows could not be read from the input.
    #[error("could not read a part of a dataset")]
    Read(#[source] ArrowError),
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

/// Opens the part in the file `path`, for example one of [`list_parts`].
///
/// # Errors
///
/// Returns an error if the file cannot be opened, or an error of [`PartReader::new`].
pub fn open_part(path: &Path) -> Result<PartReader<File>, DatasetError> {
    let file = File::open(path).map_err(|source| DatasetError::Open {
        path: path.to_owned(),
        source,
    })?;

    PartReader::new(file)
}

/// A reader of one part of a dataset from the input `R`, an iterator over its rows in batches as
/// they were written.
///
/// A part whose writer was interrupted, or is still running, is read up to its last complete batch.
/// This is not an error; [`is_finished`](Self::is_finished) tells such a part apart.
pub struct PartReader<R> {
    schema: SchemaRef,
    stream: StreamReader<BufReader<R>>,
    /// Whether there is nothing more to read.
    ended: bool,
    finished: bool,
}

impl<R: Read + Seek> PartReader<R> {
    /// Creates a reader of the part in `input` and reads its header.
    ///
    /// # Errors
    ///
    /// Returns an error if the header is incomplete, the part has another version than
    /// [`FORMAT_VERSION`] or reading fails.
    pub fn new(input: R) -> Result<Self, DatasetError> {
        let stream = StreamReader::try_new_buffered(input, None).map_err(|error| {
            if is_input_error(&error) {
                DatasetError::Read(error)
            } else {
                DatasetError::IncompleteHeader(error)
            }
        })?;

        let schema = stream.schema();
        let version = schema.metadata().get("format_version");
        if version != Some(&FORMAT_VERSION.to_string()) {
            return Err(DatasetError::Version(version.cloned()));
        }

        Ok(Self {
            schema,
            stream,
            ended: false,
            finished: false,
        })
    }

    /// Returns the header given to the writer, with `format_version`.
    pub fn header(&self) -> &Metadata {
        self.schema.metadata()
    }

    /// Returns the columns of the rows.
    pub fn columns(&self) -> &Fields {
        self.schema.fields()
    }

    /// Returns whether the end mark of [`PartWriter::finish`] was read, so that the part has all
    /// rows of its writer. It is `false` until the iterator has returned `None`.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Returns the next batch, or `None` at the end mark, at the end of the input and at an
    /// incomplete or damaged batch.
    fn read_batch(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        let start = self.stream.get_mut().stream_position()?;

        match self.stream.next() {
            Some(Ok(rows)) => Ok(Some(rows)),
            Some(Err(error)) if is_input_error(&error) => Err(error),
            Some(Err(_)) => Ok(None),
            None => {
                // the stream ends in the same way at the end of the input, without the mark
                let end = self.stream.get_mut().stream_position()?;
                self.finished = end - start == END_MARK_LENGTH;

                Ok(None)
            }
        }
    }
}

impl<R: Read + Seek> Iterator for PartReader<R> {
    type Item = Result<RecordBatch, DatasetError>;

    /// Returns the next batch of rows, or an error if reading from the input fails, after which
    /// there are no more batches.
    fn next(&mut self) -> Option<Self::Item> {
        if self.ended {
            return None;
        }

        let rows = self.read_batch().map_err(DatasetError::Read).transpose();
        self.ended = !matches!(rows, Some(Ok(_)));

        rows
    }
}

/// Returns whether `error` is a failure of the input, e.g. of the disk, and not of its content,
/// which ends too early or is damaged.
fn is_input_error(error: &ArrowError) -> bool {
    matches!(error, ArrowError::IoError(_, source) if source.kind() != io::ErrorKind::UnexpectedEof)
}

#[cfg(test)]
mod tests {
    use std::io::{
        Cursor,
        SeekFrom,
    };
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef,
        Float64Array,
        UInt32Array,
    };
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

    /// Returns the columns of the first `n` rows, without the schema: that of read rows has the
    /// header, which the written ones lack.
    fn expected(n: u32) -> Vec<Vec<ArrayRef>> {
        (0..n).map(|i| row(i).columns().to_vec()).collect()
    }

    /// Returns the columns of the rows that `reader` has left.
    fn read<R: Read + Seek>(reader: &mut PartReader<R>) -> Vec<Vec<ArrayRef>> {
        reader.map(|rows| rows.unwrap().columns().to_vec()).collect()
    }

    /// Returns a finished part with 3 rows and the numbers of bytes up to the end of the header and
    /// of each row.
    fn part() -> (Vec<u8>, Vec<usize>) {
        let mut writer = PartWriter::new(Vec::new(), columns(), header()).unwrap();
        // the output has the header and every row without `finish`
        let mut ends = vec![writer.stream.get_ref().get_ref().len()];
        for i in 0..3 {
            writer.write(&row(i)).unwrap();
            ends.push(writer.stream.get_ref().get_ref().len());
        }

        (writer.finish().unwrap(), ends)
    }

    #[test]
    fn test_round_trip() {
        let mut reader = PartReader::new(Cursor::new(part().0)).unwrap();

        assert_eq!(reader.header()["input"], r#"{"entrance": 0}"#);
        assert_eq!(reader.header()["format_version"], FORMAT_VERSION.to_string());
        assert_eq!(*reader.columns(), columns().into());

        assert!(!reader.is_finished());
        assert_eq!(read(&mut reader), expected(3));
        assert!(reader.is_finished());
        assert!(reader.next().is_none());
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
        let (part, ends) = part();

        for cut in 0..part.len() {
            let reader = PartReader::new(Cursor::new(&part[..cut]));
            if cut < ends[0] {
                assert!(matches!(reader, Err(DatasetError::IncompleteHeader(_))), "cut at {cut}");
                continue;
            }

            let mut reader = reader.unwrap();
            let complete = ends[1..].iter().filter(|&&end| end <= cut).count();
            assert_eq!(read(&mut reader), expected(complete as u32), "cut at {cut} of {ends:?}");
            assert!(!reader.is_finished(), "cut at {cut} of {ends:?}");
        }
    }

    /// After a crash of the computer, a file can have zeros in place of the last data.
    #[test]
    fn test_zeros_at_end() {
        let (mut part, ends) = part();
        part[ends[2]..].fill(0);
        let mut reader = PartReader::new(Cursor::new(part)).unwrap();

        assert_eq!(read(&mut reader), expected(2));
        assert!(!reader.is_finished());
    }

    #[test]
    fn test_other_version() {
        for version in [None, Some("1")] {
            let header = version.map(|x| ("format_version".to_owned(), x.to_owned()));
            let schema = Schema::new_with_metadata(columns(), header.into_iter().collect::<Metadata>());
            let part = StreamWriter::try_new(Vec::new(), &schema).unwrap().into_inner().unwrap();

            let Err(DatasetError::Version(found)) = PartReader::new(Cursor::new(part)) else {
                panic!("version {version:?} should be rejected")
            };
            assert_eq!(found.as_deref(), version);
        }
    }

    /// An input that fails instead of reading beyond its content.
    struct FailingInput(Cursor<Vec<u8>>);

    impl Read for FailingInput {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.0.read(buf)? {
                0 => Err(io::Error::other("disk failure")),
                n => Ok(n),
            }
        }
    }

    impl Seek for FailingInput {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.0.seek(pos)
        }
    }

    #[test]
    fn test_failing_input() {
        let (part, ends) = part();
        let input = |end: usize| FailingInput(Cursor::new(part[..end].to_vec()));

        assert!(matches!(PartReader::new(input(ends[0] - 1)), Err(DatasetError::Read(_))));

        // between two rows and inside of one
        for end in [ends[1], ends[2] - 1] {
            let mut reader = PartReader::new(input(end)).unwrap();
            assert!(reader.next().unwrap().is_ok());
            assert!(matches!(reader.next(), Some(Err(DatasetError::Read(_)))));
            assert!(reader.next().is_none());
            assert!(!reader.is_finished());
        }
    }

    #[test]
    fn test_different_columns() {
        let mut writer = PartWriter::new(Vec::new(), columns()[..1].to_vec(), header()).unwrap();

        assert!(matches!(writer.write(&row(0)), Err(DatasetError::Write(_))));
    }
}
