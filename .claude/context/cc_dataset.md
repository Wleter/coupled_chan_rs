<!-- synced: e0de0c6 -->
# cc_dataset

Datasets of calculation results written by many processes at once (RM-7): a directory of part files,
one per writer, each an Arrow IPC stream with a header. Prototype, not used by any crate yet.

**Depends on (internal):** none · **Used by:** nobody yet (planned: `cc_calculations`).

External: `arrow-array`, `arrow-schema` (both re-exported), `arrow-ipc`, `thiserror`.

## Files

### `src/part.rs`
- `create_part(dir, columns, header) -> Result<PartWriter<File>>` — new file
  `<unix seconds>-<random hex>.arrows` with `create_new`; random number from `RandomState`.
- `PartWriter<W: Write>` — `new` (writes schema and header, adds `format_version`),
  `write(&RecordBatch)` (checks columns, flushes every call), `finish() -> W` (end mark).
- `DatasetError` (`Create { path, source }`, `Write(ArrowError)`), `FORMAT_VERSION`,
  `PART_EXTENSION`.

## Conventions and invariants

- A part is written by one writer only and never reopened.
- Header values are strings; structured ones are JSON.
- `write` hands data to the operating system but does not `fsync`: rows survive a killed process,
  not necessarily a crash of the node.
- 8-byte buffer alignment instead of the default 64, for the size of one-row batches.
