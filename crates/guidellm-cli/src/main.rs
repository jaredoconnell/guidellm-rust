//! GuideLLM Rust CLI — `run` and `export` with Python-compatible flag shapes.

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use guidellm_benchmark::{
    benchmark_generative_text, export_report, AboveBarsWriter, ConsoleOptions, InteractiveConsole,
};
use guidellm_config::{
    cli_field_list, create_config_document, merge_scenario_files, require_output_kind,
    to_yaml_string, OutputArgs, RunSpec, ScenarioError, ScenarioInput,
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
    /// Create a YAML benchmark configuration from the run options.
    Config(ConfigArgs),
    /// Load a saved benchmark report and re-export to JSON/YAML.
    Export(ExportArgs),
    /// Start a mock OpenAI/vLLM-compatible server for testing.
    #[command(name = "mock-server")]
    MockServer(MockServerArgs),
    // `preprocess` is intentionally not registered yet. Add
    // `Preprocess(PreprocessArgs)` here and a `src/preprocess.rs` implementation
    // that reuses the dataset options; do not duplicate `CommonRunOptions`.
}

/// Options shared by `run` and `config` (upstream `common_run_options`).
#[derive(Args, Debug, Clone)]
struct CommonRunOptions {
    /// Scenario/config file (repeatable; later files override earlier ones).
    #[arg(long = "config", visible_alias = "scenario", short = 'c')]
    config: Vec<PathBuf>,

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

#[derive(Args, Debug)]
struct RunArgs {
    #[command(flatten)]
    common: CommonRunOptions,
}

#[derive(Args, Debug)]
struct ConfigArgs {
    #[command(flatten)]
    common: CommonRunOptions,

    /// Where to write the YAML configuration (`-` for stdout).
    #[arg(value_name = "OUTPUT", default_value = "-")]
    output: String,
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
///
/// Workers are re-exec'd before the Tokio runtime starts: forking a live
/// multi-thread runtime is unsafe, while a fresh process is not. SO_REUSEPORT
/// lets every child bind the same port.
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

    /// Output formats (repeatable; `kind=console|json|yaml|html|csv`).
    /// Default: console, json, html, and csv.
    #[arg(long = "output")]
    outputs: Vec<String>,
}

fn env_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}

fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    // Re-exec worker processes before the runtime starts. Forking a live
    // multi-thread runtime is unsafe; a fresh exec is not.
    if let Commands::MockServer(args) = &cli.command {
        if args.workers == 0 {
            eprintln!("Error: --workers must be at least 1");
            return std::process::ExitCode::FAILURE;
        }
        if args.workers > 1 {
            return finish(supervise_workers(args));
        }
    }
    let result = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")
        .and_then(|runtime| runtime.block_on(dispatch(cli)));
    finish(result)
}

/// Print the error and map failures to an exit code.
///
/// Value-parse failures (YAML/ArgString/scenario parse) map to 2, matching
/// upstream Click usage errors; I/O, validation, and runtime failures exit 1.
fn finish(result: Result<()>) -> std::process::ExitCode {
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err:#}");
            let parse = err
                .downcast_ref::<ScenarioError>()
                .is_some_and(ScenarioError::is_parse_failure)
                || err
                    .downcast_ref::<guidellm_config::ArgStringParseError>()
                    .is_some();
            if parse {
                std::process::ExitCode::from(2)
            } else {
                std::process::ExitCode::FAILURE
            }
        }
    }
}

/// Set up the tracing subscriber for the chosen subcommand (routing logs
/// above the progress bars for an interactive `run`) and dispatch to it.
///
/// The live console is created before the subscriber so every log line can be
/// printed above the bars; non-interactive commands write logs to stderr.
async fn dispatch(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Run(args) => {
            let interactive = !args.common.disable_console
                && !args.common.disable_console_interactive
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
        Commands::Config(args) => {
            let _logs = tracing_subscriber::fmt()
                .with_env_filter(env_filter())
                .with_target(false)
                .with_writer(io::stderr)
                .set_default();
            write_config(args)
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

/// `guidellm run`: merge config files/CLI args/overrides into one scenario and
/// execute it, driving the optional live progress console.
async fn run(args: RunArgs, mut live: Option<InteractiveConsole>) -> Result<()> {
    let spec = build_run_spec(&args.common)?;
    let scenario = match guidellm_config::build_run_scenario(&spec) {
        Ok(scenario) => scenario,
        Err(ScenarioError::KindConfig(msg)) => bail!("{msg}"),
        Err(err) => return Err(anyhow::Error::from(err).context("merge scenario/cli")),
    };
    info!("resolved benchmark configuration; starting run");
    let console = ConsoleOptions {
        interactive: live.is_some(),
        print_tables: !args.common.disable_console,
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

/// Build a `RunSpec` from shared CLI options, merging `--config` files in order.
///
/// `--override` is declared with `num_args = 2`, so values arrive as a flat
/// `KEY, VALUES` sequence; pair them up for [`RunSpec`].
fn build_run_spec(common: &CommonRunOptions) -> Result<RunSpec> {
    if !common.overrides.len().is_multiple_of(2) {
        bail!("--override expects KEY VALUES pairs");
    }
    let overrides: Vec<(String, String)> = common
        .overrides
        .chunks_exact(2)
        .map(|pair| (pair[0].clone(), pair[1].clone()))
        .collect();
    let config = if common.config.is_empty() {
        None
    } else {
        Some(merge_scenario_files(&common.config).context("load scenario")?)
    };
    Ok(RunSpec {
        config,
        backend: common.backend.clone(),
        tokenizer: common.tokenizer.clone(),
        profile: common.profile.clone(),
        constraints: common.constraints.clone(),
        data: common.data.clone(),
        data_column_mapper: common.data_column_mapper.clone(),
        data_loader: common.data_loader.clone(),
        data_preprocessors: common.data_preprocessors.clone(),
        data_finalizer: common.data_finalizer.clone(),
        metrics: common.metrics.clone(),
        seed: common.seed.clone(),
        labels: common.labels.clone(),
        outputs: common.outputs.clone(),
        overrides,
    })
}

/// `guidellm config`: write the resolved scenario as YAML. Values the user did
/// not supply are omitted and API keys are masked.
fn write_config(args: ConfigArgs) -> Result<()> {
    let spec = build_run_spec(&args.common)?;
    let overrides = spec.override_maps()?;
    let benchmarks = if overrides.is_empty() {
        None
    } else {
        Some(
            overrides
                .iter()
                .cloned()
                .map(serde_json::Value::Object)
                .collect(),
        )
    };
    let input = ScenarioInput {
        config: spec.config.clone(),
        cli_fields: spec.spec_fields()?,
        benchmarks,
        labels: spec.labels_map()?,
    };
    let document = create_config_document(input).context("build config")?;
    let text = to_yaml_string(&document).context("serialize config")?;
    if args.output == "-" {
        io::stdout()
            .write_all(text.as_bytes())
            .context("write config")?;
    } else {
        std::fs::write(&args.output, text).context("write config")?;
    }
    Ok(())
}

/// `guidellm export`: reload a saved report and re-run its output writers.
///
/// Defaults match upstream Python: console, JSON, HTML, and CSV. Explicit
/// `--output` values are kind-checked before the report is loaded.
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
                // Propagate the original error so `finish` can classify it;
                // matching only `KindConfig` silently dropped the rest.
                require_output_kind("--output", item)?;
            }
        }
        serde_json::from_value(v).context("parse outputs")?
    };
    export_report(&args.path, &outputs).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse failures exit 2; runtime failures exit 1.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn finish_maps_exit_codes() {
        let parse = anyhow::Error::new(ScenarioError::Parse("bad".into()));
        assert_eq!(finish(Err(parse)), std::process::ExitCode::from(2));
        let arg = anyhow::Error::new(guidellm_config::ArgStringParseError::InvalidPair(
            "x".into(),
        ));
        assert_eq!(finish(Err(arg)), std::process::ExitCode::from(2));
        assert_eq!(
            finish(Err(anyhow::anyhow!("boom"))),
            std::process::ExitCode::FAILURE
        );
        assert_eq!(finish(Ok(())), std::process::ExitCode::SUCCESS);
    }

    /// Override values are paired by position.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn override_values_are_paired() {
        let cli = Cli::parse_from([
            "guidellm",
            "run",
            "--override",
            "profile.streams",
            "1,5",
            "--override",
            "constraints[0].seconds",
            "60,120",
        ]);
        let Commands::Run(args) = cli.command else {
            panic!("expected run");
        };
        let spec = build_run_spec(&args.common).unwrap();
        assert_eq!(
            spec.overrides,
            vec![
                ("profile.streams".into(), "1,5".into()),
                ("constraints[0].seconds".into(), "60,120".into()),
            ]
        );
    }
}
