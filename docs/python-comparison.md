# Python and Rust Behavior Comparison

This document compares the Rust port with the Python GuideLLM implementation in
the sibling checkout (`../guidellm`). It is organized by command and calls out
where behavior is missing or different. It describes the current source in both
checkouts, not a promise of future parity.

Use `--help` on either implementation to confirm the option surface:

```bash
cargo run --release --bin guidellm -- run --help
uv run guidellm run --help
```

## Summary

The CLI shape, ArgString/`--override` syntax, profile and constraint names,
console table titles, and report schema version are deliberately aligned. The
main gaps are in the command set, backend kinds, dataset kinds and pipeline
stages, collectors, plotting, and Python's environment/configuration system.

| Command | Rust status | Main gaps |
| --- | --- | --- |
| `run` | Partial | Only `openai_http`; fewer dataset kinds; preprocessors and finalizer are parsed but not executed; no collectors; no plot output; no built-in scenarios; no `GUIDELLM__` configuration |
| `config` | Partial | Same option gaps as `run`; JSON/YAML files only, no built-in scenario names |
| `export` | Partial | Plot output unsupported; Python report JSON/YAML input supported |
| `mock-server` | Parity | Routes and flags match; Rust also serves `/v1/embeddings` and `/pooling` |
| `preprocess dataset` | Missing | Entire command is absent |
| `env` | Missing | Entire command is absent |
| `trace-load-timing` | Rust only | Developer diagnostic binary, not a `guidellm` subcommand |

A feature marked "parsed but not executed" is accepted by the CLI and preserved
in the resolved config/report, but does not change how requests are built. Some
of those configurations run in Python and do not run here.

## `guidellm run`

### Common options

| Option | Status | Notes |
| --- | --- | --- |
| `--config`, `--scenario`, `-c` | Partial | Repeated JSON/YAML files merge left-to-right and CLI values win, as in Python. Built-in scenario names such as `rhaiis/concurrent-1k-1k-equal` are not supported. |
| `--backend` | Partial | `openai_http` only. See [Backends](#backends). |
| `--tokenizer` | Parity | `kind=huggingface_auto` plus the `hf_auto` alias. |
| `--profile` | Parity | All profiles in the local upstream checkout are present. See [Profiles](#profiles). |
| `--constraint` | Parity | All constraints and `stopping_scope` are present. See [Constraints](#constraints). |
| `--data` | Partial | Fewer kinds and narrower loader semantics. See [Data sources](#data-sources). |
| `--data-column-mapper` | Partial | Rust accepts the two mapper kinds, `generative_column_mapper` and `pooling_column_mapper`. Python types this field as any preprocessor, though the mapper kinds are the intended use. |
| `--data-loader` | Partial | `samples` and `prefetch_factor` are honored. `shuffle` and `num_workers` are ignored; `buffer_turns` parses but is unused. Python uses `shuffle` and warns that `num_workers != 1` is unsupported. |
| `--data-preprocessor` | Parsed only | Accepted and stored, but preprocessor kinds are not executed. Use `--data-column-mapper` for column mapping. |
| `--data-finalizer` | Parsed only | Accepted and stored for round-trips. The run always uses the built-in generative finalizer; Python's `tool_call_mode` is not configurable here. |
| `--metrics` | Parity | `kind=generative` with `sample_size`, `prefer_response_metrics`, `confidence`, `slo`, and custom `warnings`. |
| `--seed` | Parity | `kind=static,value=N`; the Rust parser also accepts a bare integer. |
| `--label`, `-l` | Parity | Repeatable `key=value` metadata. |
| `--output` | Partial | `console`, `json`, `yaml`, `html`, `csv`; `plot` is accepted for loading but fails if selected. Default run outputs remain JSON + CSV. |
| `--override KEY VALUES` | Parity | Same blank-carry-forward and per-strategy expansion rules, including arbitrary dotted paths. |
| `--disable-console`, `--disable-console-outputs` | Parity | Same intent. |
| `--disable-console-interactive`, `--disable-progress` | Parity | Same intent. |
| `--collector` | Missing | Collectors are not implemented. Python supports `prometheus` and `vllm_server_info`. |
| `GUIDELLM__...` environment configuration | Missing | Python populates the scenario through pydantic settings, `.env`, and variables such as `GUIDELLM__DEFAULT_RESULTS_DIR`. Rust has no equivalent. |
| Logging | Different | Rust uses `tracing` plus `RUST_LOG` on stderr. Python uses loguru and its `GUIDELLM__LOGGING__*` settings, including optional log-file configuration. |

### Backends

| Backend `kind` | Python | Rust |
| --- | --- | --- |
| `openai_http` | Yes | Yes |
| `openai_websocket` | Yes | No |
| `vllm_python` / `vllm_python_async` | Yes | No |
| `vllm_python_batch` | Yes | No |

`openai_http` supports the same request formats in both implementations:

- `/v1/chat/completions`
- `/v1/completions`
- `/v1/responses`
- `/v1/embeddings`
- `/pooling`
- `/v1/audio/transcriptions`
- `/v1/audio/translations`
- `/v1/audio/speech`

The Rust `openai_http` configuration covers `target`, `model`, `request_format`,
`api_key`, `api_routes`, `timeout`, `timeout_connect`, `http2`,
`follow_redirects`, `verify`, `validate_backend`, `stream`, `max_tokens`,
`server_history`, `extras`, `tool_call_missing_behavior`,
`multiturn_reasoning`, `audio_output_sample_rate`, and
`audio_output_channels`.

Missing from the Rust backend configuration:

- `api_key_file` (Python can read a bearer token from a file; Rust only accepts
  `api_key` inline).
- All non-HTTP backend kinds.

Model resolution also differs. Python resolves the served model from the backend
independently, using `GET /v1/models` when needed. Rust prefers the tokenizer
model: if `--backend model=` is empty but the tokenizer model is set, that
tokenizer identifier becomes the served model. Set `model=` explicitly when the
server expects a different name.

### Profiles

Both implementations support `synchronous`, `concurrent`, `users`,
`throughput`, `constant` (alias `async`), `poisson`, `sweep`, `goodput`,
`replay`, and `knee`. Per-profile `warmup`, `cooldown`, `rampup_duration`, and
`prefetch` are present.

Profile semantics follow the Python implementation, including:

- `sweep` runs synchronous, throughput, and interpolated constant/Poisson steps.
- `users` keeps a user slot bound to one conversation session and takes think
  time from the dataset's `requeue_delay`.
- `replay` schedules from trace timestamps and ignores derived think time.
- `goodput` searches for the highest rate meeting the configured SLO.
- `knee` estimates where output throughput stops increasing.

### Constraints

Both implementations support all of these, including the `stopping_scope`
option:

- `max_requests`
- `min_requests`
- `max_duration`
- `max_errors`
- `max_error_rate` (`window`)
- `max_global_error_rate` (`minimum`)
- `over_saturation` (`mode` and detection thresholds)

### Data sources

Supported by both:

| Kind | Notes |
| --- | --- |
| `synthetic_text` | Multiturn conversation DAGs, branches, tool-call turns, delays. See the differences below. |
| `synthetic_audio` | `sine`, `noise`, and `silence` content; `wav`, `mp3`, `flac`, `ogg`, and `aac`. |
| `json_file`, `parquet_file`, `text_file`, `csv_file`, `arrow_file` | Columnar tables. Rust reads the files directly; Python loads them through Hugging Face `datasets`. |
| `tar_file` | Rust reads text/JSON samples; Python uses the `webdataset` loader. |
| `db_file` | SQLite only in both. Rust requires `load_kwargs.sql`. |
| `huggingface`, `hf` | Rust reads JSON, JSONL, or Parquet snapshots from the Hub. Python additionally supports dataset scripts, local dataset directories, and the wider `datasets` loader surface. |
| `trace_synthetic`, `mooncake`, `weka`, `otel` (`opentelemetry`) | Trace replay formats. |

Python-only data kinds:

- `synthetic_image`
- `synthetic_video`
- `hdf5_file`
- `in_memory_dict`
- `in_memory_dict_list`
- `in_memory_item_list`

Other data-pipeline differences:

- **Synthetic text:** Python supports `prefix_count`, `prefix_tokens`, and
  `prefix_buckets` for controlled prefix-cache sharing. Rust does not. Rust also
  exposes `filler=zipf|faker|debug|corpus` and `filler_path`, which are
  Rust-specific extensions; Python's synthetic text schema does not have those
  fields. The defaults also differ: Python fills prompts with seeded Faker
  lorem text, while Rust defaults to `filler=zipf` (English words sampled from a
  Zipf distribution). **If the goal is a performance comparison with Python
  GuideLLM, set `filler=faker`:** Python always uses seeded Faker lorem, and the
  default Zipf text produces a different workload, so results from the two
  implementations are not otherwise comparable. The Rust Faker implementation
  targets the same `en_US` `Faker.text()` budgets. Seed derivation and
  tokenization can still differ, so match the model, tokenizer, seed, and data
  parameters, and treat the result as the same workload class rather than
  byte-identical input. See
  [Choosing a Synthetic Prompt Filler](synthetic-fillers.md) for the full
  tradeoffs.
- **Preprocessors:** Python runs `encode_media`, `generative_column_mapper`,
  `pooling_column_mapper`, `tool_calling_message_extractor`, and `turn_pivot`.
  Rust only implements the column-mapper behavior; other preprocessor kinds are
  accepted for config/report round-trips but not executed.
- **Finalizer:** Python's `generative` finalizer offers
  `tool_call_mode=client|server`. Rust always applies its built-in generative
  finalization and ignores `--data-finalizer`.
- **Loader:** Rust is an in-process streaming loader, not a PyTorch
  `DataLoader`. `--data-loader kind=pytorch,samples=N` is honored; `shuffle`,
  `num_workers`, and `buffer_turns` do not change behavior.
- **`load_kwargs`:** Both accept the field, but Rust interprets a small set of
  keys (`split`, CSV `delimiter`, Hugging Face `name`, database `sql`) rather
  than forwarding all keys to Hugging Face `datasets`.

### Metrics, warnings, and collectors

Both implementations produce the Python schema-v2 metrics: status breakdowns,
TTFT/ITL/latency distributions, confidence intervals, token and word/character
statistics, SLO attainment, goodput, server throughput, and post-run warnings.

`kind=generative` options match: `sample_size`, `prefer_response_metrics`,
`confidence`, `slo`, and `warnings` rule trees.

Collectors are the notable gap. Python attaches a `collectors` list to each
benchmark, with `prometheus` and `vllm_server_info` implementations. Rust has no
`--collector` option and writes no collector results.

### Outputs

| Output | Python | Rust |
| --- | --- | --- |
| `console` | Yes | Yes |
| `json` | Yes | Yes |
| `yaml` | Yes | Yes |
| `html` | Yes | Yes |
| `csv` | Yes | Yes |
| `plot` | Yes | No |

- Default `run` outputs are JSON + CSV in both. Console summary tables are
  printed independently unless console output is disabled.
- Default `export` outputs are console + JSON + HTML + CSV in both.
- Rust accepts `kind=plot` in a loaded Python report so that the report can be
  re-exported, but selecting plot for generation fails validation.
- Relative output paths resolve against the process working directory in Rust.
  Python additionally honors `GUIDELLM__DEFAULT_RESULTS_DIR`.
- The console tables use the same titles as Python. The HTML template, CSS, and
  JavaScript assets are shared with Python, but the Rust renderer assembles the
  embedded data separately.

### Reports and interoperability

Both implementations write schema version 2 reports with `metadata.version = 2`.
The Rust `export` command accepts JSON or YAML reports. For JSON, if the typed
Rust model cannot deserialize a Python report, export falls back to the raw JSON
shape; YAML input always goes through the typed model.

Metadata differs in a few visible places:

- Rust writes `metadata.python_version = "rust"`.
- Rust writes a `guidellm_version` with a `+rust` suffix, for example
  `0.1.0+rust`.
- The `platform` string is the Rust target OS name.

These fields are informational; the report body follows the Python schema shape.

## `guidellm config`

Both commands accept the same common `run` options and write YAML. Examples:

```bash
uv run guidellm config --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=8 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  benchmark.yaml

cargo run --release --bin guidellm -- config \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=8 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  benchmark.yaml
```

Differences:

- Python `--config`/`--scenario` accepts a built-in scenario name or a file.
  Rust accepts only a file path.
- Rust inherits all `run` option gaps: no `--collector`, only `openai_http`, no
  Python-only data kinds, and preprocessors/finalizer are only stored.
- Values the user did not set are omitted, and API keys are masked, as in
  Python.
- `-` or no positional output writes to stdout in both.

## `guidellm export`

Both commands load a saved report and re-run output writers.

```bash
# Python
uv run guidellm export benchmarks.json

# Rust
cargo run --release --bin guidellm -- export benchmarks.json
```

Matching behavior:

- Positional report path; default is `./benchmarks.json`.
- `--output` is repeatable and defaults to console + JSON + HTML + CSV.
- JSON and YAML input are supported.
- Supports re-exporting Python schema-v2 reports as JSON, YAML, HTML, or CSV.

Differences:

- `kind=plot` is not implemented. Rust fails rather than writing a PNG.
- Rust validates output kinds before reading the report. Python loads the report
  first, then validates the output configurations.
- Rust re-serializes typed reports through its own model. If a Python report uses
  fields outside that model, the raw JSON fallback is used only when typed
  deserialization fails.
- Rust has no `GUIDELLM__DEFAULT_RESULTS_DIR`; relative paths use the current
  directory.

## `guidellm mock-server`

The command-line flags and defaults are aligned:

`--host`, `--port`, `--workers`, `--model`, `--processor`,
`--request-latency`, `--request-latency-std`, `--ttft-ms`, `--ttft-ms-std`,
`--itl-ms`, `--itl-ms-std`, `--output-tokens`, `--output-tokens-std`,
`--image-tokens`, `--video-tokens`, `--audio-tokens-per-second`,
`--fail-after-requests`, `--max-concurrent-requests`,
`--log-request-received`.

Both also support `GUIDELLM_MOCK_SERVER_*` environment variables.

Behavior differences:

- Rust emits exactly the requested token length when the request sets
  `ignore_eos` (GuideLLM's synthetic profiles); Python always takes
  `min(--output-tokens, max_tokens)`. Rust's simulation ceiling is 100,000
  output tokens.
- Neither implementation uses a real tokenizer by default. Pass `--processor`
  for prompt-token counts from the model tokenizer; Rust warns at startup when
  it is unset.

Route differences:

| Route | Python | Rust |
| --- | --- | --- |
| `GET /health` | Yes | Yes |
| `GET /v1/models` | Yes | Yes |
| `POST /v1/chat/completions` | Yes | Yes |
| `POST /v1/completions` | Yes | Yes |
| `POST /v1/responses` | Yes | Yes |
| `POST /v1/audio/speech` | Yes | Yes |
| `POST /v1/audio/transcriptions` | Yes | Yes |
| `POST /v1/audio/translations` | Yes | Yes |
| `POST /tokenize` | Yes | Yes |
| `POST /detokenize` | Yes | Yes |
| `POST /v1/embeddings` | No | **Yes** |
| `POST /pooling` | No | **Yes** |

Both mock servers expose `GET /health`, so the default `validate_backend=true`
works against either one. Set `validate_backend=false` only when a different
server does not implement `/health`.

Other differences:

- Python runs workers through Sanic. Rust re-executes worker processes and uses
  `SO_REUSEPORT` to share the listening port.
- Both accept `--request-latency` / `--request-latency-std`, but mock timing is
  driven by TTFT and inter-token latency in both implementations.
- Both charge prompt tokens for image, video, and audio content parts using the
  same defaults.

## Commands With No Rust Counterpart

### `guidellm preprocess dataset`

Python processes a dataset to target prompt and output token sizes, with
strategies `ignore`, `concatenate`, `pad`, and `error`, and optionally pushes the
result to the Hugging Face Hub:

```bash
uv run guidellm preprocess dataset \
  'kind=json_file,path=input.json' \
  output.json \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --strategy kind=ignore,prompt_tokens=128,output_tokens=64
```

This entire command is absent from the Rust port. `--data-preprocessor` on
`run` is not a substitute, and it does not execute preprocessors.

### `guidellm env`

Python prints the resolved `GUIDELLM__*` settings:

```bash
uv run guidellm env
```

Rust has no equivalent command and no pydantic-settings layer.

## Rust-Only Tooling

The Rust workspace has a developer diagnostic that is not a `guidellm`
subcommand. It times trace dataset loading against graph construction:

```bash
cargo run --release -p guidellm-cli --bin trace-load-timing -- \
  --data 'kind=weka,source.kind=huggingface,source.source=semianalysisai/cc-traces-weka-no-subagents-051226' \
  --tokenizer 'kind=huggingface_auto,model=Qwen/Qwen3-0.6B'
```

This has no Python counterpart in the CLI.

## Execution Model and Error Behavior

- **Process model:** Python uses worker processes (spawn or forkserver) around
  the scheduler. Rust is a single process with a multithreaded Tokio runtime.
  This changes CPU utilization, worker-pool tuning, and some timing overhead, but
  not the CLI contract.
- **Progress display:** Both show an in-place progress display and keep log lines
  above it. Rust falls back to interval status logs when stderr is not a TTY.
- **Exit codes:** Rust maps argument/YAML/ArgString parse failures to exit code
  `2`, matching Click usage errors, and I/O, validation, and runtime failures to
  `1`.
- **`--version` text:** Rust prints `guidellm 0.1.0`; Python prints
  `guidellm version: <version>`.

## Checklist Before Copying a Python Command

1. Replace `uv run guidellm` with
   `cargo run --release --bin guidellm --`. The `--` is optional when a
   subcommand such as `run` comes next, and required when the first GuideLLM
   argument is an option such as `--version` or `--help`.
2. If `--config` names a built-in scenario, extract it to a YAML/JSON file.
3. If the backend is not `openai_http`, it is unsupported.
4. If the data kind is `synthetic_image`, `synthetic_video`, `hdf5_file`, or an
   in-memory kind, it is unsupported.
5. If the command uses `--collector`, collectors will not run.
6. If the command requests `kind=plot`, use `kind=html` instead.
7. If the server lacks `GET /health`, add `validate_backend=false`.
8. If the command relies on `GUIDELLM__*` environment variables, pass the
   equivalent CLI flags or scenario file instead.
