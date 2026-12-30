//! Datasets of calculation results written by many processes at once.
//!
//! A dataset is a directory of part files. Every writer creates its own part ([`create_part`]) and
//! never opens the part of another one, so any number of processes, also on different nodes of a
//! cluster, can add to a dataset at the same time without locks.
//!
//! A part is an [Arrow IPC stream]: a schema with the names and types of the columns and a header
//! of key–value pairs, followed by batches of rows. It is complete in itself and can be read by any
//! Arrow implementation, for example `pyarrow.ipc.open_stream`. If a writer is interrupted, its
//! part keeps all rows written before. Rows are forced to disk every few seconds ([`SyncedFile`]),
//! so that a crash of the computer loses only the last ones. The parts of a dataset are listed by
//! [`list_parts`] and read by [`open_part`].
//!
//! [Arrow IPC stream]: https://arrow.apache.org/docs/format/Columnar.html#ipc-streaming-format

mod list;
mod part;
mod synced_file;

pub use arrow_array;
pub use arrow_schema;
pub use list::{
    list_row,
    list_rows,
    list_type,
};
pub use part::{
    DatasetError,
    FORMAT_VERSION,
    PART_EXTENSION,
    PartReader,
    PartWriter,
    create_part,
    list_parts,
    open_part,
};
pub use synced_file::{
    SYNC_INTERVAL,
    SyncedFile,
};
