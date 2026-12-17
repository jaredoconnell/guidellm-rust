//! Bounded graph buffer between a dataset producer and the benchmark scheduler.
//!
//! The producer appends [`ConversationGraph`]s on one thread. `min_prefetch`
//! decides when the benchmark clock may start: `0` starts immediately, a
//! positive count waits for that many conversations, and `-1` waits until the
//! producer finishes. `prefetch_factor` is how many graphs may sit ahead of the
//! cursor; it does not delay the clock.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use guidellm_schemas::ConversationGraph;
use tracing::warn;

use crate::DataError;

const STARVE_WARN_INTERVAL: Duration = Duration::from_secs(30);

/// One ordered dataset that yields conversation graphs.
pub trait GraphSource: Send {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError>;
}

struct FeedState {
    graphs: Vec<ConversationGraph>,
    /// Graphs at indexes below this have been taken by the active cursor.
    released: usize,
    /// When false, the producer does not block (strategy finished or preload).
    backpressure: bool,
    finished: bool,
    error: Option<Arc<DataError>>,
    /// Times a cursor blocked on an empty queue while the producer was running.
    starvation_events: u64,
    last_starve_warn: Option<Instant>,
}

struct Inner {
    state: Mutex<FeedState>,
    cv: Condvar,
    /// `0` starts immediately, positive waits for that many graphs, `-1` waits
    /// until the producer finishes. [`GraphFeed::wait_for`] replaces this
    /// before each strategy.
    min_prefetch: AtomicI64,
    /// When set, dropping a cursor keeps the `prefetch_factor` cap. An
    /// indefinite source would otherwise build without a bound.
    indefinite: AtomicBool,
    /// Maximum graphs queued ahead of the cursor. `0` means no cap.
    prefetch_factor: u32,
    /// Set once a cursor exists, so preload can fill `min_prefetch` first.
    cursor_started: AtomicBool,
    /// Live cursors. Consumed graphs are compacted only when there is one, so
    /// another cursor's absolute index cannot be invalidated.
    active_cursors: AtomicUsize,
    cycle: bool,
    /// Set by [`GraphFeed::stop`] and [`FeedControl::stop`]. The producer exits
    /// at the next graph boundary, and cursors stop instead of cycling.
    stop: AtomicBool,
    /// Turns built inside the conversation that has not been queued yet.
    in_progress: Arc<AtomicU64>,
}

/// Cloneable handle that stops a [`GraphFeed`] from another thread.
///
/// The benchmark signal handler holds one so Ctrl-C can wake a cursor that is
/// blocked on the producer.
#[derive(Clone)]
pub struct FeedControl {
    inner: Arc<Inner>,
}

impl FeedControl {
    /// Wake every waiter and tell the producer to exit after the current graph.
    pub fn stop(&self) {
        stop_inner(&self.inner);
    }
}

/// Shared cache filled by a background producer.
pub struct GraphFeed {
    inner: Arc<Inner>,
    join: Option<JoinHandle<()>>,
}

/// Read cursor over graphs produced so far. Dropping it releases backpressure
/// so the producer can finish the cache for later strategies.
pub struct FeedCursor {
    inner: Arc<Inner>,
    index: usize,
    released_backpressure: bool,
}

impl GraphFeed {
    /// Spawn `source` on a dedicated thread. Call [`wait_ready`] before the first strategy.
    pub fn spawn(
        min_prefetch: i64,
        prefetch_factor: u32,
        cycle: bool,
        mut source: Box<dyn GraphSource>,
        in_progress: Arc<AtomicU64>,
    ) -> Self {
        let inner = Arc::new(Inner {
            state: Mutex::new(FeedState {
                graphs: Vec::new(),
                released: 0,
                backpressure: prefetch_factor > 0 || min_prefetch > 0,
                finished: false,
                error: None,
                starvation_events: 0,
                last_starve_warn: None,
            }),
            cv: Condvar::new(),
            min_prefetch: AtomicI64::new(min_prefetch),
            indefinite: AtomicBool::new(false),
            prefetch_factor,
            cursor_started: AtomicBool::new(false),
            active_cursors: AtomicUsize::new(0),
            cycle,
            stop: AtomicBool::new(false),
            in_progress,
        });
        let producer = Arc::clone(&inner);
        let join = thread::spawn(move || loop {
            if producer.is_stopped() {
                producer.mark_finished(None);
                break;
            }
            match source.next_graph() {
                Ok(Some(graph)) => {
                    if !producer.push(graph) {
                        producer.mark_finished(None);
                        break;
                    }
                }
                Ok(None) => {
                    producer.mark_finished(None);
                    break;
                }
                Err(err) => {
                    producer.mark_finished(Some(Arc::new(err)));
                    break;
                }
            }
        });
        Self {
            inner,
            join: Some(join),
        }
    }

    /// Keep the prefetch cap after a strategy cursor is dropped.
    ///
    /// Finite datasets release the cap so the rest of the source can cache.
    /// An indefinite source, such as synthetic text with no sample cap, must
    /// stay bounded for the whole run.
    pub fn retain_prefetch_cap(&self) {
        self.inner.indefinite.store(true, Ordering::SeqCst);
    }

    /// Block until `count` conversations are built, or the producer finishes.
    ///
    /// `0` returns immediately. A positive count waits for that many graphs.
    /// `-1` waits until the producer finishes. The preload cap rises to at
    /// least a positive count so the producer is not stuck under `prefetch_factor`
    /// before a cursor exists.
    pub fn wait_for(&self, count: i64) -> Result<(), DataError> {
        self.wait_for_with(count, |_| {})
    }

    /// Like [`wait_for`], calling `tick(graphs)` about once a second.
    pub fn wait_for_with(&self, count: i64, tick: impl FnMut(usize)) -> Result<(), DataError> {
        self.inner.min_prefetch.store(count, Ordering::SeqCst);
        if let Ok(mut state) = self.inner.state.lock() {
            if !state.finished && (count != 0 || self.inner.prefetch_factor > 0) {
                state.backpressure = true;
            }
        }
        self.inner.cv.notify_all();
        self.wait_ready_with(tick)
    }

    /// Block until the spawn-time `min_prefetch` is satisfied, or the producer finishes.
    ///
    /// `min_prefetch == 0` returns immediately.
    pub fn wait_ready(&self) -> Result<(), DataError> {
        self.wait_ready_with(|_| {})
    }

    /// Like [`wait_ready`], calling `tick(graphs)` about once a second so the
    /// caller can refresh a status line while conversations are built.
    pub fn wait_ready_with(&self, mut tick: impl FnMut(usize)) -> Result<(), DataError> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.inner.is_stopped() {
                return Ok(());
            }
            if let Some(err) = &state.error {
                return Err(DataError::Feed(Arc::clone(err)));
            }
            let graphs = state.graphs.len();
            if prefetch_ready(self.inner.prefetch_target(), graphs, state.finished) {
                return Ok(());
            }
            drop(state);
            tick(graphs);
            state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.inner.is_stopped() {
                return Ok(());
            }
            if let Some(err) = &state.error {
                return Err(DataError::Feed(Arc::clone(err)));
            }
            let still_waiting = !prefetch_ready(
                self.inner.prefetch_target(),
                state.graphs.len(),
                state.finished,
            );
            if !still_waiting {
                continue;
            }
            let (guard, timeout) = self
                .inner
                .cv
                .wait_timeout(state, Duration::from_secs(1))
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
            if timeout.timed_out() {
                continue;
            }
        }
    }

    pub fn cursor(&self) -> FeedCursor {
        self.inner.active_cursors.fetch_add(1, Ordering::SeqCst);
        self.inner.cursor_started.store(true, Ordering::SeqCst);
        if let Ok(mut state) = self.inner.state.lock() {
            state.backpressure = self.inner.prefetch_factor > 0;
            state.released = 0;
        }
        self.inner.cv.notify_all();
        FeedCursor {
            inner: Arc::clone(&self.inner),
            index: 0,
            released_backpressure: false,
        }
    }

    pub fn produced(&self) -> usize {
        self.inner.state.lock().map(|s| s.graphs.len()).unwrap_or(0)
    }

    /// True once the producer has finished or the feed was stopped.
    pub fn is_finished(&self) -> bool {
        self.inner.state.lock().map(|s| s.finished).unwrap_or(true)
    }

    pub fn starvation_events(&self) -> u64 {
        self.inner
            .state
            .lock()
            .map(|s| s.starvation_events)
            .unwrap_or(0)
    }

    /// Handle the signal task can use to stop this feed.
    pub fn control(&self) -> FeedControl {
        FeedControl {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Wake every waiter and tell the producer to exit after the current graph.
    pub fn stop(&self) {
        stop_inner(&self.inner);
    }

    /// Block until the producer thread exits.
    pub fn join(&mut self) {
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for GraphFeed {
    fn drop(&mut self) {
        // Detach instead of joining. The current conversation may still be
        // tokenizing; waiting for the rest of the file keeps the process up
        // after the report. `stop` wakes cursors immediately.
        self.stop();
        drop(self.join.take());
    }
}

/// Record when the loader accepted the graph on each root's `timings.queued`.
fn stamp_loader_queued(graph: &mut ConversationGraph) {
    let queued_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    for id in graph.root_node_ids() {
        if let Some(info) = graph.request_infos.get_mut(&id) {
            if info.timings.queued.is_none() {
                info.timings.queued = Some(queued_at);
            }
        }
    }
}

fn stop_inner(inner: &Inner) {
    inner.stop.store(true, Ordering::SeqCst);
    if let Ok(mut state) = inner.state.lock() {
        state.backpressure = false;
        state.finished = true;
    }
    inner.cv.notify_all();
}

impl Inner {
    fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Queue `graph`. Returns false when the feed was stopped and the graph
    /// was discarded.
    fn push(&self, graph: ConversationGraph) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.is_stopped() {
                return false;
            }
            if !state.backpressure {
                break;
            }
            let ahead = state.graphs.len().saturating_sub(state.released);
            let Some(limit) = self.ahead_limit() else {
                break;
            };
            // Stay under the cap. The preload cap is at least `min_prefetch`
            // so the clock can start before a cursor exists to drain the queue.
            if ahead < limit {
                break;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if self.is_stopped() {
            return false;
        }
        self.in_progress.store(0, Ordering::Relaxed);
        let mut graph = graph;
        stamp_loader_queued(&mut graph);
        state.graphs.push(graph);
        drop(state);
        self.cv.notify_all();
        true
    }

    /// Graphs allowed ahead of the cursor. `None` means the producer is not capped.
    fn prefetch_target(&self) -> i64 {
        self.min_prefetch.load(Ordering::SeqCst)
    }

    fn ahead_limit(&self) -> Option<usize> {
        let factor = self.prefetch_factor as usize;
        let target = self.prefetch_target();
        // Before a cursor exists, the cap has to cover the wait target.
        // Otherwise a count above `prefetch_factor` never becomes ready.
        if !self.cursor_started.load(Ordering::SeqCst) {
            if target < 0 {
                return None;
            }
            if target > 0 {
                let need = target as usize;
                let cap = factor.max(need);
                return Some(cap.max(1));
            }
        }
        if factor == 0 {
            return None;
        }
        Some(factor)
    }

    fn mark_finished(&self, error: Option<Arc<DataError>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.finished = true;
        state.error = error;
        drop(state);
        self.cv.notify_all();
    }
}

impl FeedCursor {
    pub fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            // Stop wins over a remaining cache, including a cycling cursor.
            if self.inner.is_stopped() {
                return Ok(None);
            }
            if self.index < state.graphs.len() {
                let graph = state.graphs[self.index].clone();
                self.index += 1;
                if state.backpressure {
                    state.released = self.index;
                }
                compact_consumed(&self.inner, &mut self.index, &mut state);
                drop(state);
                self.inner.cv.notify_all();
                return Ok(Some(graph));
            }
            if state.finished {
                // A producer failure is not exhaustion: surface it instead of
                // ending the strategy or restarting a cycling cursor from the
                // partial cache.
                if let Some(err) = &state.error {
                    return Err(DataError::Feed(Arc::clone(err)));
                }
                if self.inner.cycle && !state.graphs.is_empty() {
                    self.index = 0;
                    continue;
                }
                return Ok(None);
            }
            let now = Instant::now();
            let should_warn = state
                .last_starve_warn
                .is_none_or(|prev| now.duration_since(prev) >= STARVE_WARN_INTERVAL);
            state.starvation_events += 1;
            if should_warn {
                state.last_starve_warn = Some(now);
                let prefetch_factor = self.inner.prefetch_factor;
                warn!(
                    prefetch_factor,
                    "data loader buffer exhausted; data loading is the bottleneck. Increase prefetch_factor, or set profile prefetch=-1 to build the dataset before the run"
                );
            }
            state = self.inner.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Drop the prefix the cursor has already returned, but only for an indefinite,
/// non-cycling source with a single cursor.
///
/// Without this, an indefinite producer appends forever and the consumed prefix
/// is never reclaimed. Compaction runs in batches (every `COMPACT_AFTER` graphs)
/// so the `Vec` shift is amortized.
fn compact_consumed(inner: &Inner, index: &mut usize, state: &mut FeedState) {
    const COMPACT_AFTER: usize = 256;
    if !inner.indefinite.load(Ordering::SeqCst)
        || inner.cycle
        || inner.active_cursors.load(Ordering::SeqCst) != 1
        || *index < COMPACT_AFTER
    {
        return;
    }
    state.graphs.drain(..*index);
    state.released = 0;
    *index = 0;
}

impl Drop for FeedCursor {
    fn drop(&mut self) {
        self.inner.active_cursors.fetch_sub(1, Ordering::SeqCst);
        if self.released_backpressure {
            return;
        }
        self.released_backpressure = true;
        if self.inner.indefinite.load(Ordering::SeqCst) {
            // Leave the cap in place and allow the next wait to raise it.
            self.inner.cursor_started.store(false, Ordering::SeqCst);
            if let Ok(mut state) = self.inner.state.lock() {
                state.released = state.graphs.len();
                state.backpressure = self.inner.prefetch_factor > 0;
            }
            self.inner.cv.notify_all();
            return;
        }
        if let Ok(mut state) = self.inner.state.lock() {
            state.backpressure = false;
            state.released = state.graphs.len();
        }
        self.inner.cv.notify_all();
    }
}

/// Whether the benchmark clock may start.
///
/// A non-positive count other than `-1` does not wait. `-1` waits until the
/// producer finishes. A positive count waits until that many conversations are
/// built, and also finishes early when the producer ends with fewer.
fn prefetch_ready(min_prefetch: i64, built: usize, finished: bool) -> bool {
    if min_prefetch == 0 || finished {
        return true;
    }
    if min_prefetch < 0 {
        return false;
    }
    built >= min_prefetch as usize
}

/// Yield graphs from an already-built list, one per call.
pub struct VecSource {
    graphs: std::vec::IntoIter<ConversationGraph>,
}

impl VecSource {
    pub fn new(graphs: Vec<ConversationGraph>) -> Self {
        Self {
            graphs: graphs.into_iter(),
        }
    }
}

impl GraphSource for VecSource {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        Ok(self.graphs.next())
    }
}
