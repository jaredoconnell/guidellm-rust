//! Time trace dataset load vs graph build (parity with `guidellm/scratch/weka_load_timing.py`).
//!
//! Phase 1 loads the trace source (HF snapshot / JSON parse). Phase 2 builds all
//! conversation graphs and decodes hash prompts — comparable to draining Python's
//! trace `IterableDataset`.
//!
//! Example:
//! ```text
//! cargo run --release -p guidellm-cli --bin trace-load-timing -- \
//!   --data 'kind=weka,source.kind=huggingface,source.source=semianalysisai/cc-traces-weka-no-subagents-051226' \
//!   --tokenizer 'kind=huggingface_auto,model=Qwen/Qwen3-0.6B'
//! ```

use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use guidellm_config::{cli_field, DataArgs, TokenizerArgs};
use guidellm_data::{build_trace_graphs_from_rows, load_trace_raw_rows_with_limit};
use guidellm_tokenizer::{HfTokenizer, Tokenizer};

#[derive(Parser, Debug)]
#[command(
    name = "trace-load-timing",
    about = "Time trace row load vs graph build (Python trace_load_timing parity)"
)]
struct Args {
    /// Trace `--data` ArgString or JSON (same as `guidellm run --data`).
    #[arg(long)]
    data: String,

    /// Tokenizer ArgString (same as `guidellm run --tokenizer`).
    #[arg(long)]
    tokenizer: String,

    /// Seed for hash prompt generation (default matches GuideLLM).
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Cap trace rows / conversations for faster timing runs (0 = no limit).
    #[arg(long = "max-conversations", default_value_t = 20)]
    max_conversations: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let data = parse_data(&args.data)?;
    if !data.is_trace() {
        anyhow::bail!("--data must be a trace format (weka, mooncake, otel, trace_synthetic)");
    }

    let tokenizer_args: TokenizerArgs = parse_tokenizer(&args.tokenizer)?;
    let model = match tokenizer_args {
        TokenizerArgs::HuggingfaceAuto { model } => model,
    };
    if model.is_empty() {
        anyhow::bail!("tokenizer model is required");
    }

    let mut status = None;
    let t0 = Instant::now();
    // Python ``deserialize`` also constructs the tokenizer before iteration.
    let hf_tokenizer = HfTokenizer::from_pretrained(&model)
        .await
        .context("load tokenizer")?;
    let tokenizer: &dyn Tokenizer = &hf_tokenizer;
    let row_limit = conversation_limit(args.max_conversations);
    if let Some(n) = row_limit {
        eprintln!("limiting to {n} conversation(s)");
    }
    let rows = load_trace_raw_rows_with_limit(&data, row_limit, &mut status)
        .await
        .context("load trace raw rows")?;
    let t1 = Instant::now();

    let graphs = build_trace_graphs_from_rows(&data, &rows, tokenizer, args.seed, &mut status)
        .context("build trace graphs")?;
    let t2 = Instant::now();

    let turns = graphs.iter().map(|g| g.nodes.len()).sum::<usize>();
    let deserialize_s = t1.duration_since(t0).as_secs_f64();
    let iterate_s = t2.duration_since(t1).as_secs_f64();
    let total_s = t2.duration_since(t0).as_secs_f64();

    println!("deserialize/load_dataset: {deserialize_s:.1}s");
    println!(
        "iterate (graph+decode):   {iterate_s:.1}s  ({} graphs, {} turns)",
        graphs.len(),
        turns
    );
    println!("total:                    {total_s:.1}s");

    Ok(())
}

fn parse_data(raw: &str) -> Result<DataArgs> {
    let (_, value) = cli_field("data", raw).context("parse --data")?;
    serde_json::from_value(value).context("deserialize DataArgs")
}

fn parse_tokenizer(raw: &str) -> Result<TokenizerArgs> {
    let (_, value) = cli_field("tokenizer", raw).context("parse --tokenizer")?;
    serde_json::from_value(value).context("deserialize TokenizerArgs")
}

fn conversation_limit(max_conversations: usize) -> Option<usize> {
    if max_conversations == 0 {
        None
    } else {
        Some(max_conversations)
    }
}
