//! Hugging Face Hub downloads with throttled tracing progress (no stderr bars).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::api::tokio::{ApiError, ApiRepo, Progress};
use hf_hub::CacheRepo;
use tracing::info;

const DOWNLOAD_PROGRESS_BYTE_INTERVAL: usize = 1024 * 1024;
const DOWNLOAD_PROGRESS_MIN_INTERVAL: Duration = Duration::from_secs(5);

/// Whether to emit a throttled progress log during an in-flight download.
///
/// Logs when either the time interval or the byte interval has elapsed since
/// the last sample, so slow and fast downloads both stay readable.
pub fn should_log_download_progress(
    downloaded: usize,
    total: usize,
    last_log_downloaded: usize,
    last_log: Instant,
    now: Instant,
) -> bool {
    if total == 0 {
        return false;
    }
    if now.duration_since(last_log) >= DOWNLOAD_PROGRESS_MIN_INTERVAL {
        return true;
    }
    let byte_delta = downloaded.saturating_sub(last_log_downloaded);
    byte_delta >= DOWNLOAD_PROGRESS_BYTE_INTERVAL
}

#[derive(Clone)]
pub struct TracingDownloadProgress {
    inner: Arc<Mutex<ProgressInner>>,
}

struct ProgressInner {
    label: String,
    repo: String,
    file: String,
    file_index: Option<usize>,
    file_count: Option<usize>,
    total: usize,
    downloaded: usize,
    started: Instant,
    last_log: Instant,
    last_log_downloaded: usize,
    logged_init: bool,
}

impl TracingDownloadProgress {
    pub fn new(
        label: &str,
        repo: &str,
        file: &str,
        file_index: Option<usize>,
        file_count: Option<usize>,
    ) -> Self {
        let now = Instant::now();
        Self {
            inner: Arc::new(Mutex::new(ProgressInner {
                label: label.to_string(),
                repo: repo.to_string(),
                file: file.to_string(),
                file_index,
                file_count,
                total: 0,
                downloaded: 0,
                started: now,
                last_log: now,
                last_log_downloaded: 0,
                logged_init: false,
            })),
        }
    }

    fn with_inner<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut ProgressInner) -> R,
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

impl Progress for TracingDownloadProgress {
    async fn init(&mut self, size: usize, filename: &str) {
        self.with_inner(|inner| {
            inner.total = size;
            inner.downloaded = 0;
            inner.started = Instant::now();
            inner.last_log = inner.started;
            inner.last_log_downloaded = 0;
            if !inner.logged_init {
                inner.logged_init = true;
                log_download_event(
                    inner,
                    filename,
                    inner.downloaded,
                    "huggingface download started",
                );
            }
        });
    }

    async fn update(&mut self, size: usize) {
        self.with_inner(|inner| {
            inner.downloaded += size;
            let now = Instant::now();
            if should_log_download_progress(
                inner.downloaded,
                inner.total,
                inner.last_log_downloaded,
                inner.last_log,
                now,
            ) {
                log_download_event(
                    inner,
                    &inner.file,
                    inner.downloaded,
                    "huggingface download progress",
                );
                inner.last_log = now;
                inner.last_log_downloaded = inner.downloaded;
            }
        });
    }

    async fn finish(&mut self) {
        self.with_inner(|inner| {
            inner.downloaded = inner.total.max(inner.downloaded);
            log_download_event(
                inner,
                &inner.file,
                inner.downloaded,
                "huggingface download finished",
            );
        });
    }
}

fn log_download_event(inner: &ProgressInner, filename: &str, downloaded: usize, message: &str) {
    // ETA extrapolates the average rate since `init`; it is omitted once the
    // file is complete or before any bytes have moved.
    let elapsed_s = inner.started.elapsed().as_secs_f64().max(1e-9);
    let bytes_per_sec = downloaded as f64 / elapsed_s;
    let percent = if inner.total > 0 {
        (downloaded as f64 / inner.total as f64) * 100.0
    } else {
        100.0
    };
    let eta_s = if inner.total > downloaded && bytes_per_sec > 0.0 {
        Some((inner.total - downloaded) as f64 / bytes_per_sec)
    } else {
        None
    };
    info!(
        label = %inner.label,
        repo = %inner.repo,
        file = filename,
        file_index = inner.file_index,
        file_count = inner.file_count,
        downloaded,
        total = inner.total,
        percent,
        bytes_per_sec,
        eta_s,
        elapsed_s,
        "{message}"
    );
}

/// Return a cached snapshot path when present; otherwise download with tracing progress.
pub async fn fetch_hub_file(
    api_repo: &ApiRepo,
    cache_repo: &CacheRepo,
    filename: &str,
    progress: TracingDownloadProgress,
) -> Result<PathBuf, ApiError> {
    if let Some(path) = cache_repo.get(filename) {
        let bytes = std::fs::metadata(&path).map(|m| m.len()).ok();
        progress.with_inner(|inner| {
            info!(
                label = %inner.label,
                repo = %inner.repo,
                file = filename,
                path = %path.display(),
                bytes,
                file_index = inner.file_index,
                file_count = inner.file_count,
                "using cached huggingface file"
            );
        });
        return Ok(path);
    }

    progress.with_inner(|inner| {
        info!(
            label = %inner.label,
            repo = %inner.repo,
            file = filename,
            file_index = inner.file_index,
            file_count = inner.file_count,
            "downloading huggingface file"
        );
    });

    api_repo.download_with_progress(filename, progress).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ## WRITTEN BY AI ##
    #[test]
    fn should_log_download_progress_time_fires_for_small_files() {
        let t0 = Instant::now();
        let later = t0 + DOWNLOAD_PROGRESS_MIN_INTERVAL + Duration::from_secs(1);
        assert!(should_log_download_progress(1, 500_000, 0, t0, later));
    }

    /// ## WRITTEN BY AI ##
    #[test]
    fn should_log_download_progress_byte_interval() {
        let t0 = Instant::now();
        let total = 10 * DOWNLOAD_PROGRESS_BYTE_INTERVAL;
        assert!(!should_log_download_progress(
            DOWNLOAD_PROGRESS_BYTE_INTERVAL - 1,
            total,
            0,
            t0,
            t0
        ));
        assert!(should_log_download_progress(
            DOWNLOAD_PROGRESS_BYTE_INTERVAL,
            total,
            0,
            t0,
            t0
        ));
    }

    /// ## WRITTEN BY AI ##
    #[test]
    fn should_log_download_progress_time_interval() {
        let t0 = Instant::now();
        let later = t0 + DOWNLOAD_PROGRESS_MIN_INTERVAL + Duration::from_secs(1);
        let total = 10 * DOWNLOAD_PROGRESS_BYTE_INTERVAL;
        assert!(should_log_download_progress(1, total, 0, t0, later));
    }
}
