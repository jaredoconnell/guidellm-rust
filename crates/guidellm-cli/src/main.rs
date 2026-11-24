//! GuideLLM Rust CLI — `run` and `export` with Python-compatible flag shapes.

use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use guidellm_benchmark::{
    benchmark_generative_text, export_report, AboveBarsWriter, ConsoleOptions, InteractiveConsole,
};
use guidellm_config::{
    cli_field_list, require_output_kind, BenchmarkScenario, OutputArgs, RunSpec, ScenarioError,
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
    /// Start a mock OpenAI/vLLM-compatible server for testing.
    #[command(name = "mock-server")]
    MockServer(MockServerArgs),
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

    /// Profile configuration (`kind=synchronous`, `kind=concurrent,streams=8`,
    /// `kind=users,users=10`, ...).
    #[arg(long)]
    profile: Option<String>,

    /// Execution constraints (repeatable).
    #[arg(long = "constraint")]
    constraints: Vec<String>,

    /// Dataset sources (repeatable; JSON or ArgString).
    #[arg(long = "data")]
    data: Vec<String>,

    /// Column selection for a columnar dataset, or `kind=pooling_column_mapper`.
    #[arg(long = "data-column-mapper")]
    data_column_mapper: Option<String>,

    /// Dataset iteration (`kind=pytorch,samples=-1`). Workers and shuffle are ignored.
    #[arg(long = "data-loader")]
    data_loader: Option<String>,

    /// Preprocessor applied to each dataset row (repeatable).
    #[arg(long = "data-preprocessor")]
    data_preprocessors: Vec<String>,

    /// Finalizer that turns samples into requests.
    #[arg(long = "data-finalizer")]
    data_finalizer: Option<String>,

    /// Metrics configuration (`kind=generative,...`).
    #[arg(long)]
    metrics: Option<String>,

    /// Random seed (`kind=static,value=42`).
    #[arg(long)]
    seed: Option<String>,

    /// Metadata label `key=value` (repeatable).
    #[arg(long = "label", short = 'l')]
    labels: Vec<String>,

    /// Output formats (repeatable; `kind=console|json|yaml|html|csv`). Default: json + csv.
    #[arg(long = "output")]
    outputs: Vec<String>,

    /// Per-strategy overrides: `--override KEY VALUES` (repeatable), e.g.
    /// `--override profile.streams 1,5,25`, `profile.rate 10,20`, or
    /// `profile.users 10,20,30`.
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
/// After the bars are cleared, the same flag sends lines to stderr instead.
#[derive(Clone)]
struct AboveBarsMakeWriter {
    multi: MultiProgress,
    drawing: Arc<AtomicBool>,
}

impl<'a> MakeWriter<'a> for AboveBarsMakeWriter {
    type Writer = AboveBarsWriter;

    fn make_writer(&'a self) -> Self::Writer {
        AboveBarsWriter::new(self.multi.clone(), Arc::clone(&self.drawing))
    }
}

/// Flags match `guidellm mock-server` in the Python project, including
/// `GUIDELLM_MOCK_SERVER_*` environment variables.
#[derive(Parser, Debug)]
struct MockServerArgs {
    /// Host address to bind the server to.
    #[arg(long, default_value = "127.0.0.1", env = "GUIDELLM_MOCK_SERVER_HOST")]
    host: String,

    /// Port number to bind the server to.
    #[arg(long, default_value_t = 8000, env = "GUIDELLM_MOCK_SERVER_PORT")]
    port: u16,

    /// Number of worker processes. Each process uses every core. Values above 1
    /// re-exec that many processes with SO_REUSEPORT.
    #[arg(long, default_value_t = 1, env = "GUIDELLM_MOCK_SERVER_WORKERS")]
    workers: u16,

    /// Name of the model to mock.
    #[arg(
        long,
        default_value = "llama-3.1-8b-instruct",
        env = "GUIDELLM_MOCK_SERVER_MODEL"
    )]
    model: String,

    /// Processor or tokenizer to use for requests.
    #[arg(long, env = "GUIDELLM_MOCK_SERVER_PROCESSOR")]
    processor: Option<String>,

    /// Request latency in seconds for non-streaming requests.
    /// Accepted for CLI compatibility. Timing uses TTFT and inter-token latency.
    #[arg(
        long,
        default_value_t = 3.0,
        env = "GUIDELLM_MOCK_SERVER_REQUEST_LATENCY"
    )]
    request_latency: f64,

    /// Request latency standard deviation in seconds (normal distribution).
    #[arg(
        long,
        default_value_t = 0.0,
        env = "GUIDELLM_MOCK_SERVER_REQUEST_LATENCY_STD"
    )]
    request_latency_std: f64,

    /// Time to first token in milliseconds for streaming requests.
    #[arg(long, default_value_t = 150.0, env = "GUIDELLM_MOCK_SERVER_TTFT_MS")]
    ttft_ms: f64,

    /// Time to first token standard deviation in milliseconds.
    #[arg(long, default_value_t = 0.0, env = "GUIDELLM_MOCK_SERVER_TTFT_MS_STD")]
    ttft_ms_std: f64,

    /// Inter-token latency in milliseconds for streaming requests.
    #[arg(long, default_value_t = 10.0, env = "GUIDELLM_MOCK_SERVER_ITL_MS")]
    itl_ms: f64,

    /// Inter-token latency standard deviation in milliseconds.
    #[arg(long, default_value_t = 0.0, env = "GUIDELLM_MOCK_SERVER_ITL_MS_STD")]
    itl_ms_std: f64,

    /// Number of output tokens for streaming requests.
    #[arg(
        long,
        default_value_t = 128,
        env = "GUIDELLM_MOCK_SERVER_OUTPUT_TOKENS"
    )]
    output_tokens: u64,

    /// Output tokens standard deviation (normal distribution).
    #[arg(
        long,
        default_value_t = 0.0,
        env = "GUIDELLM_MOCK_SERVER_OUTPUT_TOKENS_STD"
    )]
    output_tokens_std: f64,

    /// Prompt tokens charged per image content part in multimodal requests.
    #[arg(long, default_value_t = 576, env = "GUIDELLM_MOCK_SERVER_IMAGE_TOKENS")]
    image_tokens: u64,

    /// Prompt tokens charged per video content part in multimodal requests.
    #[arg(
        long,
        default_value_t = 1024,
        env = "GUIDELLM_MOCK_SERVER_VIDEO_TOKENS"
    )]
    video_tokens: u64,

    /// Prompt tokens charged per estimated second of audio input.
    #[arg(
        long,
        default_value_t = 25.0,
        env = "GUIDELLM_MOCK_SERVER_AUDIO_TOKENS_PER_SECOND"
    )]
    audio_tokens_per_second: f64,

    /// After this many generation requests, return HTTP 500 for subsequent
    /// generation requests.
    #[arg(long, env = "GUIDELLM_MOCK_SERVER_FAIL_AFTER_REQUESTS")]
    fail_after_requests: Option<u64>,

    /// Limit in-flight generation requests (others wait).
    #[arg(long, env = "GUIDELLM_MOCK_SERVER_MAX_CONCURRENT_REQUESTS")]
    max_concurrent_requests: Option<usize>,

    /// Log each request when it arrives.
    #[arg(
        long,
        default_value_t = false,
        env = "GUIDELLM_MOCK_SERVER_LOG_REQUEST_RECEIVED"
    )]
    log_request_received: bool,
}

impl MockServerArgs {
    fn to_config(&self) -> guidellm_mock_server::MockServerConfig {
        guidellm_mock_server::MockServerConfig {
            host: self.host.clone(),
            port: self.port,
            workers: self.workers,
            model: self.model.clone(),
            processor: self.processor.clone().filter(|value| !value.is_empty()),
            request_latency: self.request_latency,
            request_latency_std: self.request_latency_std,
            ttft_ms: self.ttft_ms,
            ttft_ms_std: self.ttft_ms_std,
            itl_ms: self.itl_ms,
            itl_ms_std: self.itl_ms_std,
            output_tokens: self.output_tokens,
            output_tokens_std: self.output_tokens_std,
            image_tokens: self.image_tokens,
            video_tokens: self.video_tokens,
            audio_tokens_per_second: self.audio_tokens_per_second,
            fail_after_requests: self.fail_after_requests,
            max_concurrent_requests: self.max_concurrent_requests,
            log_request_received: self.log_request_received,
            reuseport: std::env::var("GUIDELLM_MOCK_SERVER_REUSEPORT")
                .ok()
                .as_deref()
                == Some("1"),
        }
    }
}

/// Spawn `args.workers` child processes (each re-running this binary as a
/// single-worker `mock-server` with `--reuseport`), and block until all exit.
fn supervise_workers(args: &MockServerArgs) -> Result<()> {
    let exe = std::env::current_exe().context("locate current executable")?;
    let mut children = Vec::with_capacity(usize::from(args.workers));
    for _ in 0..args.workers {
        let mut cmd = Command::new(&exe);
        cmd.arg("mock-server")
            .arg("--host")
            .arg(&args.host)
            .arg("--port")
            .arg(args.port.to_string())
            .arg("--workers")
            .arg("1")
            .arg("--model")
            .arg(&args.model)
            .arg("--request-latency")
            .arg(args.request_latency.to_string())
            .arg("--request-latency-std")
            .arg(args.request_latency_std.to_string())
            .arg("--ttft-ms")
            .arg(args.ttft_ms.to_string())
            .arg("--ttft-ms-std")
            .arg(args.ttft_ms_std.to_string())
            .arg("--itl-ms")
            .arg(args.itl_ms.to_string())
            .arg("--itl-ms-std")
            .arg(args.itl_ms_std.to_string())
            .arg("--output-tokens")
            .arg(args.output_tokens.to_string())
            .arg("--output-tokens-std")
            .arg(args.output_tokens_std.to_string())
            .arg("--image-tokens")
            .arg(args.image_tokens.to_string())
            .arg("--video-tokens")
            .arg(args.video_tokens.to_string())
            .arg("--audio-tokens-per-second")
            .arg(args.audio_tokens_per_second.to_string())
            .env("GUIDELLM_MOCK_SERVER_REUSEPORT", "1");
        if let Some(processor) = &args.processor {
            cmd.arg("--processor").arg(processor);
        }
        if let Some(limit) = args.fail_after_requests {
            cmd.arg("--fail-after-requests").arg(limit.to_string());
        }
        if let Some(limit) = args.max_concurrent_requests {
            cmd.arg("--max-concurrent-requests").arg(limit.to_string());
        }
        if args.log_request_received {
            cmd.arg("--log-request-received");
        }
        children.push(cmd.spawn().context("spawn mock server worker")?);
    }
    let mut failed = false;
    for child in &mut children {
        let status = child.wait().context("wait for mock server worker")?;
        if !status.success() {
            failed = true;
        }
    }
    if failed {
        bail!("one or more mock server workers exited with an error");
    }
    Ok(())
}

async fn mock_server(args: MockServerArgs) -> Result<()> {
    info!(
        host = %args.host,
        port = args.port,
        model = %args.model,
        "GuideLLM mock server starting"
    );
    guidellm_mock_server::serve(args.to_config())
        .await
        .context("mock server")?;
    Ok(())
}

#[derive(Parser, Debug)]
struct ExportArgs {
    /// Path to the saved benchmark report (default: ./benchmarks.json).
    #[arg(default_value = "benchmarks.json")]
    path: PathBuf,

    /// Output formats (repeatable; `kind=console|json|yaml|html`). Default: console.
    #[arg(long = "output")]
    outputs: Vec<String>,
}

fn env_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Re-exec worker processes before the runtime starts. Forking a live
    // multi-thread runtime is unsafe; a fresh exec is not.
    if let Commands::MockServer(args) = &cli.command {
        if args.workers == 0 {
            bail!("--workers must be at least 1");
        }
        if args.workers > 1 {
            return supervise_workers(args);
        }
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?
        .block_on(dispatch(cli))
}

/// Set up the tracing subscriber for the chosen subcommand (routing logs
/// above the progress bars for an interactive `run`) and dispatch to it.
async fn dispatch(cli: Cli) -> Result<()> {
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
                    .with_writer(AboveBarsMakeWriter {
                        multi: ui.multi(),
                        drawing: ui.drawing(),
                    })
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
        Commands::MockServer(args) => {
            let _logs = tracing_subscriber::fmt()
                .with_env_filter(env_filter())
                .with_target(false)
                .with_writer(io::stderr)
                .set_default();
            mock_server(args).await
        }
    }
}

/// `guidellm run`: merge CLI args/overrides into a [`BenchmarkScenario`] and
/// execute it, driving the optional live progress console.
async fn run(args: RunArgs, mut live: Option<InteractiveConsole>) -> Result<()> {
    let base = if let Some(path) = &args.config {
        Some(BenchmarkScenario::load_file(path).context("load scenario")?)
    } else {
        None
    };

    if !args.overrides.len().is_multiple_of(2) {
        bail!("--override expects KEY VALUES pairs");
    }
    // `args.overrides.len()` is confirmed even above, so this consumes the
    // flat KEY, VALUE, KEY, VALUE, ... list in pairs without cloning strings.
    let mut overrides_iter = args.overrides.into_iter();
    let mut overrides = Vec::with_capacity(overrides_iter.len() / 2);
    while let (Some(key), Some(value)) = (overrides_iter.next(), overrides_iter.next()) {
        overrides.push((key, value));
    }

    let scenario = match guidellm_config::build_run_scenario(&RunSpec {
        config: base,
        backend: args.backend,
        tokenizer: args.tokenizer,
        profile: args.profile,
        constraints: args.constraints,
        data: args.data,
        data_column_mapper: args.data_column_mapper,
        data_loader: args.data_loader,
        data_preprocessors: args.data_preprocessors,
        data_finalizer: args.data_finalizer,
        metrics: args.metrics,
        seed: args.seed,
        labels: args.labels,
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
    // shows the cursor. `benchmark_generative_text` already clears it before
    // printing tables, so dropping it here is enough (`clear()` is also
    // idempotent via `Drop`, in case of an early return above).
    let report = benchmark_generative_text(scenario, console, live.as_mut()).await?;
    drop(live);
    info!(
        benchmarks = report.benchmarks.len(),
        "benchmark run finished"
    );
    Ok(())
}

/// `guidellm export`: reload a saved report and re-run its output writers.
async fn export(args: ExportArgs) -> Result<()> {
    let outputs = if args.outputs.is_empty() {
        // Default export to console so Python/Rust reports can be compared visually.
        vec![
            OutputArgs::Console,
            OutputArgs::Json {
                path: "benchmarks.json".into(),
            },
            OutputArgs::Html {
                path: "benchmarks.html".into(),
            },
            OutputArgs::Csv {
                path: "benchmarks.csv".into(),
            },
        ]
    } else {
        let (_k, v) = cli_field_list("outputs", &args.outputs)?;
        if let Some(items) = v.as_array() {
            for item in items {
                if let Err(ScenarioError::KindConfig(msg)) = require_output_kind("--output", item) {
                    bail!("{msg}");
                }
            }
        }
        serde_json::from_value(v).context("parse outputs")?
    };
    export_report(&args.path, &outputs).await?;
    Ok(())
}
