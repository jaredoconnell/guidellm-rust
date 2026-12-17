//! Run synchronous dataset loaders on Tokio's blocking pool.
//!
//! File, Parquet, Arrow, and SQLite readers are CPU/disk bound and do not
//! await. Calling them directly from an `async fn` parks a runtime worker for
//! the whole load, so every async entry point goes through these helpers.

use crate::DataError;

/// Await a synchronous loader without blocking the async runtime.
pub(crate) async fn run_blocking<T, F>(load: F) -> Result<T, DataError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, DataError> + Send + 'static,
{
    tokio::task::spawn_blocking(load)
        .await
        .map_err(join_error)?
}

/// Like [`run_blocking`], but the loader reports status strings through a
/// callback. Messages are drained on the async task (which owns `LoadStatus`)
/// while the blocking work runs.
pub(crate) async fn run_blocking_with_progress<T, F, P>(
    load: F,
    mut on_progress: P,
) -> Result<T, DataError>
where
    T: Send + 'static,
    F: FnOnce(&mut dyn FnMut(String)) -> Result<T, DataError> + Send + 'static,
    P: FnMut(String),
{
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let handle = tokio::task::spawn_blocking(move || {
        let mut progress = move |message: String| {
            // The receiver outlives the blocking work; a closed channel only
            // means the load future was dropped.
            let _ = sender.send(message);
        };
        load(&mut progress)
    });
    // The sender drops when the loader returns, ending the loop.
    while let Some(message) = receiver.recv().await {
        on_progress(message);
    }
    handle.await.map_err(join_error)?
}

fn join_error(error: tokio::task::JoinError) -> DataError {
    DataError::Message(format!("dataset loader task failed: {error}"))
}
