//! GuideLLM Rust CLI — `run` and `export` with Python-compatible flag shapes.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use guidellm_benchmark::{benchmark_generative_text, export_report};
use guidellm_config::{cli_field, cli_field_list, parse_overrides, BenchmarkScenario, OutputArgs};
use serde_json::{Map, Value};
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "guidellm",
    about = "GuideLLM Rust — SLO-aware LLM inference benchmarking",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a benchmark against a generative model.
    Run(RunArgs),
    /// Load a saved benchmark report and re-export to JSON/YAML.
    Export(ExportArgs),
}

#[derive(Parser, Debug)]
struct RunArgs {
    /// Builtin scenario name or path to config file.
    #[arg(long = "config", visible_alias = "scenario", short = 'c')]
    config: Option<PathBuf>,

    /// Backend configuration (`kind=openai_http,...`).
    #[arg(long)]
    backend: Option<String>,

    /// Tokenizer configuration (`kind=huggingface_auto,model=...`).
    #[arg(long)]
    tokenizer: Option<String>,

    /// Profile configuration (`kind=synchronous` or `kind=concurrent,...`).
    #[arg(long)]
    profile: Option<String>,

    /// Execution constraints (repeatable).
    #[arg(long = "constraint")]
    constraints: Vec<String>,

    /// Dataset sources (repeatable; JSON or ArgString).
    #[arg(long = "data")]
    data: Vec<String>,

    /// Output formats (repeatable; `kind=console|json|yaml`). Default: console + json.
    #[arg(long = "output")]
    outputs: Vec<String>,

    /// Per-strategy overrides: `--override KEY VALUES` (repeatable).
    #[arg(long = "override", num_args = 2, value_names = ["KEY", "VALUES"])]
    overrides: Vec<String>,
}

#[derive(Parser, Debug)]
struct ExportArgs {
    /// Path to the saved benchmark report (default: ./benchmarks.json).
    #[arg(default_value = "benchmarks.json")]
    path: PathBuf,

    /// Output formats (repeatable; `kind=console|json|yaml`). Default: console.
    #[arg(long = "output")]
    outputs: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Run(args) => run(args).await,
        Commands::Export(args) => export(args).await,
    }
}

async fn run(args: RunArgs) -> Result<()> {
    let base = if let Some(path) = &args.config {
        Some(BenchmarkScenario::load_file(path).context("load scenario")?)
    } else {
        None
    };

    let mut fields = Map::new();
    if let Some(raw) = &args.backend {
        let (k, v) = cli_field("backend", raw)?;
        fields.insert(k, v);
    }
    if let Some(raw) = &args.tokenizer {
        let (k, v) = cli_field("tokenizer", raw)?;
        fields.insert(k, v);
    }
    if let Some(raw) = &args.profile {
        let (k, mut v) = cli_field("profile", raw)?;
        // Coerce concurrent streams scalar → list.
        if let Some(obj) = v.as_object_mut() {
            if let Some(streams) = obj.get("streams").cloned() {
                if streams.is_number() {
                    obj.insert("streams".into(), Value::Array(vec![streams]));
                }
            }
        }
        fields.insert(k, v);
    }
    if !args.constraints.is_empty() {
        let (k, v) = cli_field_list("constraints", &args.constraints)?;
        fields.insert(k, v);
    }
    if !args.data.is_empty() {
        let (k, v) = cli_field_list("data", &args.data)?;
        fields.insert(k, v);
    }
    if !args.outputs.is_empty() {
        let (k, v) = cli_field_list("outputs", &args.outputs)?;
        fields.insert(k, v);
    } else if base.is_none() {
        fields.insert(
            "outputs".into(),
            Value::Array(vec![
                serde_json::json!({"kind": "console"}),
                serde_json::json!({"kind": "json"}),
            ]),
        );
    }

    // Pair override KEY VALUES from flat vec.
    if !args.overrides.len().is_multiple_of(2) {
        bail!("--override expects KEY VALUES pairs");
    }
    let pairs: Vec<(String, String)> = args
        .overrides
        .chunks(2)
        .map(|c| (c[0].clone(), c[1].clone()))
        .collect();
    let override_maps = parse_overrides(&pairs).context("parse overrides")?;

    // Defaults required when no scenario: profile + backend + data.
    if base.is_none() {
        if !fields.contains_key("backend") {
            bail!("--backend is required (or provide --config)");
        }
        if !fields.contains_key("data") {
            bail!("--data is required (or provide --config)");
        }
        if !fields.contains_key("profile") {
            fields.insert("profile".into(), serde_json::json!({"kind": "synchronous"}));
        }
        if !fields.contains_key("tokenizer") {
            fields.insert(
                "tokenizer".into(),
                serde_json::json!({"kind": "huggingface_auto"}),
            );
        }
    }

    let scenario =
        BenchmarkScenario::merge_cli(base, fields, override_maps).context("merge scenario/cli")?;
    info!("resolved benchmark configuration; starting run");
    let report = benchmark_generative_text(scenario).await?;
    info!(
        benchmarks = report.benchmarks.len(),
        "benchmark run finished"
    );
    Ok(())
}

async fn export(args: ExportArgs) -> Result<()> {
    let outputs = if args.outputs.is_empty() {
        // Default export to console so Python/Rust reports can be compared visually.
        vec![OutputArgs::Console]
    } else {
        let (_k, v) = cli_field_list("outputs", &args.outputs)?;
        serde_json::from_value(v).context("parse outputs")?
    };
    export_report(&args.path, &outputs).await?;
    Ok(())
}
