use std::fs::File;
use std::io::{
    self,
    Write,
};
use std::time::{
    Duration,
    Instant,
};

/// The shortest time between two flushes of a [`SyncedFile`] that force the data to disk.
pub const SYNC_INTERVAL: Duration = Duration::from_secs(5);

/// A file whose flushes force the written data to disk, at most once per [`SYNC_INTERVAL`].
///
/// Data that is only written survives a killed process, but not a crash of the computer. Forcing it
/// to disk takes milliseconds or longer, which the interval keeps small compared with the time of
/// the calculations. A flush within the interval does nothing, so the data written then waits for
/// the first flush after it or for [`sync`](Self::sync).
#[derive(Debug)]
pub struct SyncedFile {
    file: File,
    last_sync: Option<Instant>,
}

impl SyncedFile {
    /// Creates a synced file of `file`. Its first flush forces the data to disk.
    pub fn new(file: File) -> Self {
        Self { file, last_sync: None }
    }

    /// Forces all written data to disk.
    ///
    /// # Errors
    ///
    /// Returns an error if the operating system cannot write the data.
    pub fn sync(&mut self) -> io::Result<()> {
        self.file.sync_data()?;
        self.last_sync = Some(Instant::now());

        Ok(())
    }
}

impl Write for SyncedFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.last_sync.is_none_or(|x| x.elapsed() >= SYNC_INTERVAL) {
            self.sync()?;
        }

        Ok(())
    }
}
