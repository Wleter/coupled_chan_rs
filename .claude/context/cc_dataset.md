<!-- synced: 5f2e319 -->
# cc_dataset

Datasets of calculation results written by many processes at once: a directory of part files,
one per writer, each an Arrow IPC stream with a header.

**Depends on (internal):** none · **Used by:** `cc_calculations`, tests of `coupled_chan_cli`.

External: `arrow-array`, `arrow-schema` (both re-exported), `arrow-buffer`, `arrow-ipc`, `thiserror`.

## Files

### `src/part.rs`
- `create_part(dir, columns, header) -> Result<PartWriter<SyncedFile>>` — new file
  `<yyyymmdd>-<hhmmss>-<random hex>.arrows` (UTC) with `create_new`; random number from `RandomState`.
- `list_parts(dir) -> io::Result<Vec<PathBuf>>` — paths of the `.arrows` files, none if `dir` does not exist.
- `PartWriter<W: Write>` — `new` (writes schema and header, adds `format_version`),
  `write(&RecordBatch)` (checks columns, flushes every call), `finish() -> W` (end mark).
- `open_part(path) -> Result<PartReader<File>>`; `PartReader<R: Read + Seek>` — `new` (checks the version), `header()`, `columns()`, iterator over the batches
  as written; ends without an error at the first incomplete or damaged batch, `is_finished()` (after the last batch) tells whether the end mark was read.
- `DatasetError` (`Create { path, source }`, `Write(ArrowError)`, `Open { path, source }`, `IncompleteHeader(ArrowError)`, `Version(Option<String>)`, `Read(ArrowError)`), `FORMAT_VERSION` (2, the reader accepts
  only the current one),
  `PART_EXTENSION`.

### `src/synced_file.rs`, `src/list.rs`
- `SyncedFile` — `Write` for `File` whose `flush` forces data to disk (`sync_data`) at most every
  `SYNC_INTERVAL` (5 s); `sync()` forces it now (call after `finish`).
- `list_type(item)`, `list_row(values)`, `list_rows(values, lengths)` — type, one row and several rows (null for the length `None`) of a list column without null items.

## Conventions and invariants

- A part is written by one writer only and never reopened.
- Header values are strings; structured ones are JSON.
- `write` flushes every call, so rows survive a killed process; with `SyncedFile` a crash of the node
  loses the rows since the last sync (≥ 5 s, more if no later row triggers the next one).
- Writers are usually processes on different cluster nodes, so nothing may rely on file locks (no SQLite
  or shared file); an interrupted part lacks the end mark but keeps its complete rows.
- The Python reader (`cc_analysis.dataset`) joins the parts, compares parameters with a relative tolerance and
  keeps the newest successful of duplicate points.
- 8-byte buffer alignment instead of the default 64, for the size of one-row batches.
