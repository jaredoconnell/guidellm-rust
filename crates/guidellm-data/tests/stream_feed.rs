//! Turn-buffer feed: preload, streaming WEKA parity, and starvation warnings.
//!
//! ## WRITTEN BY AI ##

use std::sync::atomic::AtomicU64;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use guidellm_config::{DataArgs, DataLoaderArgs, FileDataArgs};
use guidellm_data::{open_graph_source, DataError, GraphFeed, GraphSource};
use guidellm_schemas::{ConversationGraph, ConversationTurnData, GenerationRequest};
use guidellm_tokenizer::Tokenizer;
use serde_json::Map;

fn idle_progress() -> Arc<AtomicU64> {
    Arc::new(AtomicU64::new(0))
}

fn one_turn(id: &str) -> ConversationGraph {
    ConversationGraph::from_turns(
        Some(id.into()),
        vec![(
            ConversationTurnData {
                node_id: id.into(),
                agent_id: "default".into(),
                parents: Vec::new(),
                columns: Default::default(),
                settings: None,
            },
            GenerationRequest::new(id, 1, None),
        )],
    )
    .unwrap()
}

struct Fails {
    yielded: bool,
}

impl GraphSource for Fails {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        if self.yielded {
            return Err(DataError::Message("loader exploded".into()));
        }
        self.yielded = true;
        Ok(Some(one_turn("only")))
    }
}

/// A producer error after prefetch must surface as an error, not as end of
/// input, and a cycling cursor must not restart from the partial cache.
///
/// ## WRITTEN BY AI ##
#[test]
fn producer_error_surfaces_instead_of_exhaustion() {
    for cycle in [false, true] {
        let mut feed = GraphFeed::spawn(
            0,
            4096,
            cycle,
            Box::new(Fails { yielded: false }),
            idle_progress(),
        );
        let start = std::time::Instant::now();
        while !feed.is_finished() && start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(feed.is_finished(), "producer did not finish");
        feed.join();
        let mut cursor = feed.cursor();
        assert!(cursor.next_graph().unwrap().is_some());
        let err = cursor
            .next_graph()
            .expect_err("producer error must surface");
        assert!(matches!(err, DataError::Feed(_)), "{err:?}");
        assert!(err.to_string().contains("loader exploded"), "{err}");
        assert!(cursor.next_graph().is_err(), "cycle must not restart");
    }
}

/// A `samples` shortfall from the loader reaches the cursor, including when
/// the cursor is cycling.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn sample_limit_error_surfaces_from_the_cursor() {
    let path =
        std::env::temp_dir().join(format!("guidellm-samples-short-{}.csv", std::process::id()));
    std::fs::write(&path, "prompt\na\nb\n").unwrap();
    let loader = DataLoaderArgs::Pytorch {
        samples: 5,
        shuffle: false,
        num_workers: 1,
        prefetch_factor: 4096,
        min_prefetch: (),
        buffer_turns: 1024,
    };
    let data = [DataArgs::CsvFile(FileDataArgs {
        path: path.to_string_lossy().into_owned(),
        load_kwargs: Map::new(),
    })];
    let mut status = None;
    let opened = open_graph_source(
        &data,
        None,
        Some(&loader),
        Arc::new(WordTokenizer),
        3,
        false,
        &mut status,
    )
    .await
    .unwrap();
    assert!(opened.cycle);
    let feed = GraphFeed::spawn(0, 4096, opened.cycle, opened.source, opened.in_progress);
    let start = std::time::Instant::now();
    while !feed.is_finished() && start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(feed.is_finished(), "producer did not finish");
    let mut cursor = feed.cursor();
    let mut served = 0;
    loop {
        match cursor.next_graph() {
            Ok(Some(_)) => served += 1,
            Ok(None) => panic!("sample shortfall must not look like exhaustion"),
            Err(err) => {
                assert!(err.to_string().contains("requested 5 samples"), "{err}");
                break;
            }
        }
    }
    assert_eq!(served, 2);
    let _ = std::fs::remove_file(path);
}

struct Gated {
    left: Vec<ConversationGraph>,
    /// After yielding `pause_after` graphs, wait until `release` is set.
    pause_after: usize,
    yielded: usize,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl GraphSource for Gated {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, guidellm_data::DataError> {
        if self.yielded == self.pause_after {
            let (lock, cv) = &*self.release;
            let mut ready = lock.lock().unwrap();
            while !*ready {
                ready = cv.wait(ready).unwrap();
            }
        }
        self.yielded += 1;
        Ok(self.left.pop())
    }
}

/// `min_prefetch=-1` does not become ready until the producer finishes.
///
/// ## WRITTEN BY AI ##
#[test]
fn min_prefetch_all_waits_for_the_full_dataset() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("b"), one_turn("a")],
        pause_after: 1,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let feed = GraphFeed::spawn(-1, 4096, false, Box::new(source), idle_progress());
        feed.wait_ready().unwrap();
        tx.send(feed.produced()).unwrap();
    });
    thread::sleep(Duration::from_millis(150));
    assert!(rx.try_recv().is_err());
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), 2);
}

/// An empty queue while the producer is still running counts as starvation.
///
/// ## WRITTEN BY AI ##
#[test]
fn starvation_warns_when_the_buffer_is_empty() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("b"), one_turn("a")],
        pause_after: 1,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    assert!(cursor.next_graph().unwrap().is_some());
    let cursor = Arc::new(Mutex::new(cursor));
    let reader = Arc::clone(&cursor);
    let handle = thread::spawn(move || reader.lock().unwrap().next_graph());
    let start = std::time::Instant::now();
    while feed.starvation_events() == 0 && start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(feed.starvation_events() >= 1);
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(handle.join().unwrap().unwrap().is_some());
}

struct Infinite {
    next: u64,
}

impl GraphSource for Infinite {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, guidellm_data::DataError> {
        self.next += 1;
        Ok(Some(one_turn(&format!("g{}", self.next))))
    }
}

/// Indefinite feeds reclaim consumed graphs instead of growing forever.
///
/// ## WRITTEN BY AI ##
#[test]
fn indefinite_feed_compacts_consumed_graphs() {
    let feed = GraphFeed::spawn(0, 4, false, Box::new(Infinite { next: 0 }), idle_progress());
    feed.retain_prefetch_cap();
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    for _ in 0..2000 {
        assert!(cursor.next_graph().unwrap().is_some());
    }
    // At most one compaction batch (256) plus the prefetch window (4) remains.
    assert!(
        feed.produced() < 300,
        "produced {} graphs after consuming 2000",
        feed.produced()
    );
    feed.stop();
}

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "word"
    }
    fn encode_len(&self, text: &str) -> Result<usize, guidellm_tokenizer::TokenizerError> {
        Ok(self.encode_ids(text)?.len())
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, guidellm_tokenizer::TokenizerError> {
        Ok(text
            .split_whitespace()
            .map(|word| {
                word.bytes()
                    .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32))
            })
            .collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, guidellm_tokenizer::TokenizerError> {
        Ok(ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(" "))
    }
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, guidellm_tokenizer::TokenizerError> {
        let ids = self.encode_ids(text)?;
        self.decode(&ids[..target_tokens.min(ids.len())])
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, guidellm_tokenizer::TokenizerError> {
        if target_tokens == 0 {
            return Ok(String::new());
        }
        let mut words = vec![unique.to_string()];
        while words.len() < target_tokens {
            words.push(format!("{fill}-{}", words.len()));
        }
        Ok(words[..target_tokens].join(" "))
    }
}

/// Streamed WEKA JSONL prompts match the batch loader.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn streamed_weka_matches_batch_prompts() {
    let path =
        std::env::temp_dir().join(format!("guidellm-weka-stream-{}.jsonl", std::process::id()));
    std::fs::write(
        &path,
        "{\"id\":\"c1\",\"requests\":[{\"t\":1,\"in\":2,\"out\":1,\"hash_ids\":[1]},{\"t\":2,\"in\":4,\"out\":1,\"hash_ids\":[1,2]}]}\n\
{\"id\":\"c2\",\"requests\":[{\"t\":3,\"in\":2,\"out\":1,\"hash_ids\":[1]}]}\n",
    )
    .unwrap();
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let mut status = None;
    let batch = guidellm_data::load_trace_graphs(&data, &WordTokenizer, 3, &mut status)
        .await
        .unwrap();
    let opened = open_graph_source(
        std::slice::from_ref(&data),
        None,
        None,
        Arc::new(WordTokenizer),
        3,
        false,
        &mut status,
    )
    .await
    .unwrap();
    let mut feed = GraphFeed::spawn(-1, 4096, opened.cycle, opened.source, opened.in_progress);
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    let mut streamed = Vec::new();
    while let Some(graph) = cursor.next_graph().unwrap() {
        streamed.push(graph);
    }
    drop(cursor);
    feed.join();
    let texts = |graphs: &[ConversationGraph]| {
        graphs
            .iter()
            .flat_map(|g| g.nodes.values().map(|n| n.request.text.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&streamed), texts(&batch));
    let _ = std::fs::remove_file(path);
}

/// Streamed WEKA JSONL derives the same requeue delays as the batch loader.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn streamed_weka_matches_batch_requeue_delays() {
    let path = std::env::temp_dir().join(format!(
        "guidellm-weka-stream-delay-{}.jsonl",
        std::process::id()
    ));
    std::fs::write(
        &path,
        "{\"id\":\"c1\",\"requests\":[{\"t\":1,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":0.5},{\"t\":2,\"in\":4,\"out\":1,\"hash_ids\":[1,2],\"api_time\":0.5}]}\n\
{\"id\":\"c2\",\"requests\":[{\"t\":3,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":0.5},{\"t\":7,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":0.5}]}\n",
    )
    .unwrap();
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let mut status = None;
    let batch = guidellm_data::load_trace_graphs(&data, &WordTokenizer, 3, &mut status)
        .await
        .unwrap();
    let opened = open_graph_source(
        std::slice::from_ref(&data),
        None,
        None,
        Arc::new(WordTokenizer),
        3,
        false,
        &mut status,
    )
    .await
    .unwrap();
    let mut feed = GraphFeed::spawn(-1, 4096, opened.cycle, opened.source, opened.in_progress);
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    let mut streamed = Vec::new();
    while let Some(graph) = cursor.next_graph().unwrap() {
        streamed.push(graph);
    }
    drop(cursor);
    feed.join();
    let delays = |graphs: &[ConversationGraph]| {
        let mut values = graphs
            .iter()
            .flat_map(|graph| {
                graph
                    .nodes
                    .values()
                    .map(|node| (node.node_id.clone(), node.settings.requeue_delay))
            })
            .collect::<Vec<_>>();
        values.sort_by(|a, b| a.0.cmp(&b.0));
        values
    };
    assert_eq!(delays(&streamed), delays(&batch));
    let _ = std::fs::remove_file(path);
}

/// Streamed WEKA JSONL applies max_concurrent_sessions like the batch loader.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn streamed_weka_matches_batch_max_concurrent_sessions() {
    let path = std::env::temp_dir().join(format!(
        "guidellm-weka-stream-max-{}.jsonl",
        std::process::id()
    ));
    std::fs::write(
        &path,
        "{\"id\":\"c1\",\"requests\":[{\"t\":0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":5}]}\n\
{\"id\":\"c2\",\"requests\":[{\"t\":0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":5}]}\n\
{\"id\":\"c3\",\"requests\":[{\"t\":0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":5}]}\n",
    )
    .unwrap();
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"max_concurrent_sessions":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let mut status = None;
    let batch = guidellm_data::load_trace_graphs(&data, &WordTokenizer, 3, &mut status)
        .await
        .unwrap();
    let opened = open_graph_source(
        std::slice::from_ref(&data),
        None,
        None,
        Arc::new(WordTokenizer),
        3,
        false,
        &mut status,
    )
    .await
    .unwrap();
    let mut feed = GraphFeed::spawn(-1, 4096, opened.cycle, opened.source, opened.in_progress);
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    let mut streamed = Vec::new();
    while let Some(graph) = cursor.next_graph().unwrap() {
        streamed.push(graph);
    }
    drop(cursor);
    feed.join();
    let stamps = |graphs: &[ConversationGraph]| {
        let mut values = graphs
            .iter()
            .flat_map(|graph| {
                graph.nodes.values().map(|node| {
                    (
                        graph.graph_id.clone(),
                        node.node_id.clone(),
                        node.settings.relative_timestamp,
                    )
                })
            })
            .collect::<Vec<_>>();
        values.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        values
    };
    let batch_stamps = stamps(&batch);
    assert_eq!(stamps(&streamed), batch_stamps);
    assert_eq!(
        batch_stamps
            .iter()
            .map(|(_, _, timestamp)| *timestamp)
            .collect::<Vec<_>>(),
        vec![Some(0.0), Some(0.0), Some(5.0)]
    );
    let _ = std::fs::remove_file(path);
}

fn n_turns(id: &str, n: usize) -> ConversationGraph {
    let turns = (0..n)
        .map(|i| {
            let node = format!("{id}-{i}");
            (
                ConversationTurnData {
                    node_id: node.clone(),
                    agent_id: "default".into(),
                    parents: Vec::new(),
                    columns: Default::default(),
                    settings: None,
                },
                GenerationRequest::new(node, 1, None),
            )
        })
        .collect();
    ConversationGraph::from_turns(Some(id.into()), turns).unwrap()
}

struct List {
    graphs: std::vec::IntoIter<ConversationGraph>,
}

impl GraphSource for List {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, guidellm_data::DataError> {
        Ok(self.graphs.next())
    }
}

/// A graph larger than the space left in the buffer must still be queued,
/// or wait_ready never starts and the producer sleeps forever.
///
/// ## WRITTEN BY AI ##
#[test]
fn oversized_graph_does_not_deadlock_the_buffer() {
    let source = List {
        graphs: vec![n_turns("small", 3), n_turns("large", 5)].into_iter(),
    };
    let feed = GraphFeed::spawn(-1, 1, false, Box::new(source), idle_progress());
    feed.wait_ready().unwrap();
    let mut cursor = feed.cursor();
    let first = cursor.next_graph().unwrap().expect("first graph");
    let second = cursor.next_graph().unwrap().expect("second graph");
    assert_eq!(first.nodes.len(), 3);
    assert_eq!(second.nodes.len(), 5);
    assert!(cursor.next_graph().unwrap().is_none());
}

/// Dropping the feed must not join a producer blocked inside `next_graph`.
///
/// ## WRITTEN BY AI ##
#[test]
fn drop_does_not_wait_for_a_blocked_producer() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("a")],
        pause_after: 0,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    let started = std::time::Instant::now();
    drop(feed);
    assert!(started.elapsed() < Duration::from_millis(500));
    let (lock, cv) = &*release;
    *lock.lock().unwrap() = true;
    cv.notify_all();
}

/// `stop` wakes a cursor blocked on an empty feed instead of waiting for the source.
///
/// ## WRITTEN BY AI ##
#[test]
fn stop_unblocks_a_waiting_cursor() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("a")],
        pause_after: 0,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    let mut cursor = feed.cursor();
    let (tx, rx) = mpsc::channel();
    let reader = thread::spawn(move || tx.send(cursor.next_graph().unwrap()).unwrap());
    thread::sleep(Duration::from_millis(100));
    feed.stop();
    assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap().is_none());
    reader.join().unwrap();
    let (lock, cv) = &*release;
    *lock.lock().unwrap() = true;
    cv.notify_all();
}

/// A stopped feed does not replay its cache when cycling is enabled.
///
/// ## WRITTEN BY AI ##
#[test]
fn stop_does_not_cycle() {
    let source = List {
        graphs: vec![one_turn("a")].into_iter(),
    };
    let mut feed = GraphFeed::spawn(-1, 4096, true, Box::new(source), idle_progress());
    feed.wait_ready().unwrap();
    feed.join();
    let mut cursor = feed.cursor();
    assert!(cursor.next_graph().unwrap().is_some());
    feed.stop();
    assert!(cursor.next_graph().unwrap().is_none());
}

/// `min_prefetch=0` is ready before the producer finishes.
///
/// ## WRITTEN BY AI ##
#[test]
fn min_prefetch_zero_does_not_wait() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("a")],
        pause_after: 0,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    let started = std::time::Instant::now();
    feed.wait_ready().unwrap();
    assert!(started.elapsed() < Duration::from_millis(400));
    assert_eq!(feed.produced(), 0);
    let (lock, cv) = &*release;
    *lock.lock().unwrap() = true;
    cv.notify_all();
}

/// A positive `min_prefetch` waits for that many graphs, then returns.
///
/// ## WRITTEN BY AI ##
#[test]
fn min_prefetch_waits_for_count() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("b"), one_turn("a")],
        pause_after: 1,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let feed = GraphFeed::spawn(2, 1, false, Box::new(source), idle_progress());
        feed.wait_ready().unwrap();
        tx.send(feed.produced()).unwrap();
    });
    thread::sleep(Duration::from_millis(150));
    assert!(rx.try_recv().is_err());
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), 2);
}

/// `prefetch_factor` stops the producer from running ahead, and does not
/// by itself make the feed ready.
///
/// ## WRITTEN BY AI ##
#[test]
fn prefetch_factor_caps_ahead_without_gating_ready() {
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let source = Gated {
        left: vec![one_turn("b"), one_turn("a")],
        pause_after: 1,
        yielded: 0,
        release: Arc::clone(&release),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    feed.wait_ready().unwrap();
    thread::sleep(Duration::from_millis(150));
    assert_eq!(feed.produced(), 1);
    let mut cursor = feed.cursor();
    assert!(cursor.next_graph().unwrap().is_some());
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(cursor.next_graph().unwrap().is_some());
}

/// A wait larger than `prefetch_factor` is not stuck before a cursor exists.
///
/// ## WRITTEN BY AI ##
#[test]
fn wait_for_raises_the_preload_cap() {
    let source = Gated {
        left: vec![one_turn("c"), one_turn("b"), one_turn("a")],
        pause_after: 99,
        yielded: 0,
        release: Arc::new((Mutex::new(true), Condvar::new())),
    };
    let feed = GraphFeed::spawn(0, 1, false, Box::new(source), idle_progress());
    feed.wait_for(3).unwrap();
    assert_eq!(feed.produced(), 3);
}

struct Forever {
    n: u64,
}

impl GraphSource for Forever {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, guidellm_data::DataError> {
        self.n += 1;
        Ok(Some(one_turn(&self.n.to_string())))
    }
}

/// An indefinite source keeps its cap after the strategy cursor is dropped.
///
/// ## WRITTEN BY AI ##
#[test]
fn indefinite_source_keeps_the_prefetch_cap() {
    let feed = GraphFeed::spawn(0, 2, false, Box::new(Forever { n: 0 }), idle_progress());
    feed.retain_prefetch_cap();
    feed.wait_for(1).unwrap();
    drop(feed.cursor());
    thread::sleep(Duration::from_millis(200));
    assert!(
        feed.produced() < 30,
        "produced {} graphs after the cursor was dropped",
        feed.produced()
    );
}
