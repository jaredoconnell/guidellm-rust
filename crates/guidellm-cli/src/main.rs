//! GuideLLM Rust CLI — `run` and `export` with Python-compatible flag shapes.

use std::io::{self, IsTerminal};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use guidellm_benchmark::{
    benchmark_generative_text, export_report, AboveBarsWriter, ConsoleOptions, InteractiveConsole,
};
use guidellm_config::{
    cli_field_list, require_kind_config, BenchmarkScenario, OutputArgs, RunSpec, ScenarioError,
    OUTPUT_KINDS,
};
use indicatif::MultiProgress;
use tracing::info;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::util::SubscriberInitExt;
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

    /// Disable setup logs, interactive progress, and the final summary tables.
    #[arg(long = "disable-console", visible_alias = "disable-console-outputs")]
    disable_console: bool,

    /// Disable the in-place progress bars. Interval status logs still print.
    #[arg(
        long = "disable-console-interactive",
        visible_alias = "disable-progress"
    )]
    disable_console_interactive: bool,
}

/// Sends each tracing event to `MultiProgress::println` so it stays above the bars.
#[derive(Clone)]
struct AboveBarsMakeWriter(MultiProgress);

impl<'a> MakeWriter<'a> for AboveBarsMakeWriter {
    type Writer = AboveBarsWriter;

    fn make_writer(&'a self) -> Self::Writer {
        AboveBarsWriter::new(self.0.clone())
    }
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

fn env_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run(args) => {
            let interactive = !args.disable_console
                && !args.disable_console_interactive
                && io::stderr().is_terminal();
            // Bars exist before the subscriber so every log line can print above them.
            let live = interactive.then(|| InteractiveConsole::start(true));
            let _logs = if let Some(ui) = &live {
                tracing_subscriber::fmt()
                    .with_env_filter(env_filter())
                    .with_target(false)
                    .with_ansi(true)
                    .with_writer(AboveBarsMakeWriter(ui.multi()))
                    .set_default()
            } else {
                tracing_subscriber::fmt()
                    .with_env_filter(env_filter())
                    .with_target(false)
                    .with_writer(io::stderr)
                    .set_default()
            };
            run(args, live).await
        }
        Commands::Export(args) => {
            let _logs = tracing_subscriber::fmt()
                .with_env_filter(env_filter())
                .with_target(false)
                .with_writer(io::stderr)
                .set_default();
            export(args).await
        }
    }
}

async fn run(args: RunArgs, mut live: Option<InteractiveConsole>) -> Result<()> {
    let base = if let Some(path) = &args.config {
        Some(BenchmarkScenario::load_file(path).context("load scenario")?)
    } else {
        None
    };

    if !args.overrides.len().is_multiple_of(2) {
        bail!("--override expects KEY VALUES pairs");
    }
    let overrides: Vec<(String, String)> = args
        .overrides
        .chunks(2)
        .map(|c| (c[0].clone(), c[1].clone()))
        .collect();

    let scenario = match guidellm_config::build_run_scenario(&RunSpec {
        config: base,
        backend: args.backend,
        tokenizer: args.tokenizer,
        profile: args.profile,
        constraints: args.constraints,
        data: args.data,
        outputs: args.outputs,
        overrides,
    }) {
        Ok(scenario) => scenario,
        Err(ScenarioError::KindConfig(msg)) => bail!("{msg}"),
        Err(err) => return Err(anyhow::Error::from(err).context("merge scenario/cli")),
    };
    info!("resolved benchmark configuration; starting run");
    let console = ConsoleOptions {
        interactive: live.is_some(),
        print_tables: !args.disable_console,
    };
    // The display is owned here so a panic or early return still drops it and
    // shows the cursor. `benchmark_generative_text` clears it before tables.
    let report = benchmark_generative_text(scenario, console, live.as_mut()).await?;
    if let Some(ui) = live.as_mut() {
        ui.clear();
    }
    drop(live);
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
        if let Some(items) = v.as_array() {
            for item in items {
                if let Err(ScenarioError::KindConfig(msg)) =
                    require_kind_config("--output", item, OUTPUT_KINDS)
                {
                    bail!("{msg}");
                }
            }
        }
        serde_json::from_value(v).context("parse outputs")?
    };
    export_report(&args.path, &outputs).await?;
    Ok(())
}
