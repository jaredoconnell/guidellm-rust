# Getting Started

This guide runs the Rust GuideLLM port against an OpenAI-compatible inference
server. It assumes you are in the workspace root:

```bash
cd guidellm_rust
```

For a command-by-command comparison with the Python implementation, see
[Python and Rust Behavior Comparison](python-comparison.md).

## Prerequisites

- Rust 1.87 or newer (`rustc --version`)
- `cargo`
- An OpenAI-compatible server, or the built-in mock server for a first run
- Network access the first time a Hugging Face tokenizer is downloaded
  (unless it is already in the local Hugging Face cache)

## Build Once

```bash
cargo build --release -p guidellm-cli
```

The binary is written to `target/release/guidellm`. Building once makes every
later `cargo run --release` start instantly.

## How to Invoke the CLI

Use `cargo run --release --bin guidellm --` before the same arguments you would
pass to the Python GuideLLM command. The standalone `--` separates Cargo's
options from GuideLLM's arguments.

Cargo stops parsing its own options at the first non-option argument. That means
`--` is optional in the common form where `run` (or `config`, `export`, or
`mock-server`) is the first GuideLLM argument. Both of these are equivalent:

```bash
cargo run --release --bin guidellm run --backend "kind=openai_http,target=http://localhost:8000"
cargo run --release --bin guidellm -- run --backend "kind=openai_http,target=http://localhost:8000"
```

Include `--` when the first GuideLLM argument starts with `-`, such as
`--version` or `--help`. Without it, Cargo consumes the option:

```bash
# Prints the GuideLLM version
cargo run --release --bin guidellm -- --version

# Cargo rejects --version as its own unknown option
cargo run --release --bin guidellm --version
```

The examples in this guide include `--` because it always works and keeps Cargo
options clearly separate from GuideLLM options.

| Python | Rust port |
| --- | --- |
| `uv run guidellm run ...` | `cargo run --release --bin guidellm -- run ...` |
| `uv run guidellm config ...` | `cargo run --release --bin guidellm -- config ...` |
| `uv run guidellm export ...` | `cargo run --release --bin guidellm -- export ...` |
| `uv run guidellm mock-server ...` | `cargo run --release --bin guidellm -- mock-server ...` |

For example, this Python command:

```bash
uv run guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=30
```

is run in this port as:

```bash
cargo run --release --bin guidellm -- run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=30
```

After building, you can also call the binary directly:

```bash
./target/release/guidellm run ...
```

CLI options use the same registry format as Python GuideLLM:
`--<option> kind=<TYPE>,key=value,...`. Use JSON or YAML when a value is nested:

```bash
--data '{"kind":"huggingface","source":"abisee/cnn_dailymail","load_kwargs":{"name":"3.0.0"}}'
```

## First Run: Mock Server

The mock server is an OpenAI/vLLM-compatible test target. Start it in one
terminal:

```bash
cargo run --release --bin guidellm -- mock-server \
  --port 8000 \
  --ttft-ms 50 \
  --itl-ms 2 \
  --output-tokens 64
```

In a second terminal, run a short benchmark against it:

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000,model=llama-3.1-8b-instruct" \
  --tokenizer "kind=huggingface_auto,model=Qwen/Qwen3-0.6B" \
  --profile "kind=concurrent,streams=4" \
  --constraint "kind=max_requests,count=20" \
  --data '{"kind":"synthetic_text","prompt_tokens":128,"output_tokens":32}'
```

Notes:

- Requests that set `ignore_eos` (as GuideLLM's synthetic profiles do) are
  emitted at exactly the requested token length. Without it, the mock caps at
  `--output-tokens`.
- Without `--processor`, prompt-token usage uses the mock word/space counter and
  will not match a model tokenizer. Pass `--processor <model>` (for example
  `--processor Qwen/Qwen3-0.6B`) for prompt-token counts from the model
  tokenizer; the server warns at startup when no processor is set.
- The backend `model` is the name sent to the server. The tokenizer `model` must
  be a real Hugging Face model or local tokenizer path.
- The first run downloads the tokenizer if it is not cached.
- Synthetic text uses Zipf-distributed English words by default. Add
  `filler=faker` to `--data` to use Faker-style lorem text, closer to Python
  GuideLLM's default synthetic content.

## Run Against a Real Server

Start any OpenAI-compatible server on `http://localhost:8000`, then run a sweep
that stops each strategy after 30 seconds. Only the `openai_http` backend is
implemented; Python's WebSocket and in-process vLLM backends are not available
here:

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions" \
  --profile "kind=sweep" \
  --constraint "kind=max_duration,seconds=30" \
  --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128"
```

If the server does not expose `GET /health`, add `validate_backend=false` to
the backend string.

When neither `--backend model=` nor `--tokenizer model=` is set, this port
discovers the model from `GET /v1/models`. If a tokenizer model is set but the
backend model is not, the tokenizer model is also used as the served model; set
`model=` explicitly if the server expects a different name. To pin it:

```bash
--backend "kind=openai_http,target=http://localhost:8000,model=Qwen/Qwen3-0.6B"
```

## Common Workflows

### Concurrent sweep with per-strategy overrides

`--override KEY VALUES` expands a profile into one strategy per value. Blank
entries reuse the previous value. Constraint durations are per strategy and do
not start at zero:

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000,timeout=30,timeout_connect=10" \
  --profile "kind=concurrent" \
  --data "kind=synthetic_text,prompt_tokens=1,output_tokens=1" \
  --constraint "kind=max_duration" \
  --override "profile.streams" "1,5,25,50" \
  --override "constraints[0].seconds" "60,120,180,240"
```

### Users profile

`users` simulates users who each hold one conversation session at a time. Think
time between turns comes from the dataset (`delay*` on synthetic data, or
recorded trace gaps):

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000" \
  --tokenizer "kind=huggingface_auto,model=Qwen/Qwen3-0.6B" \
  --profile "kind=users,users=10,rampup_duration=10" \
  --constraint "kind=max_requests,count=100" \
  --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128,turns=5,delay=5"
```

See the users notes in the top-level [`README.md`](../README.md) for the details
of session binding, rampup, and trace-derived delays.

### Save and reuse a configuration

`config` writes the resolved scenario as YAML. Use `-` or omit the output path
for stdout:

```bash
cargo run --release --bin guidellm -- config \
  --backend "kind=openai_http,target=http://localhost:8000" \
  --profile "kind=concurrent,streams=8" \
  --constraint "kind=max_duration,seconds=60" \
  --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128" \
  benchmark.yaml
```

```bash
cargo run --release --bin guidellm -- run --config benchmark.yaml
```

`--config` (alias `--scenario`, `-c`) is repeatable; later files override
earlier ones. CLI options override the file. This port accepts scenario file
paths, not Python's built-in scenario names such as
`rhaiis/concurrent-1k-1k-equal`.

### Re-export a report

`export` loads a JSON or YAML report and re-runs the output writers. It defaults
to console, JSON, HTML, and CSV, matching Python:

```bash
cargo run --release --bin guidellm -- export benchmarks.json
```

Console only:

```bash
cargo run --release --bin guidellm -- export benchmarks.json --output kind=console
```

## Outputs and Logs

A normal `run` prints the summary tables, live progress (when stderr is a TTY),
and writes `benchmarks.json` plus `benchmarks.csv` by default. The console table
titles match Python GuideLLM:

- `Run Summary Info`
- `Request Token Statistics (Completed Requests)`
- `Request Latency Statistics (Completed Requests)`
- `Server Throughput Statistics (All Requests)`

Select outputs explicitly with repeatable `--output` flags:

```bash
--output kind=json,path=results/run.json \
--output kind=yaml,path=results/run.yaml \
--output kind=html,path=results/run.html \
--output kind=csv,path=results/run.csv \
--output kind=console
```

`kind=plot` is accepted when loading a Python report but cannot be generated by
this port.

Logging uses `tracing` and the `RUST_LOG` filter (default `info`):

```bash
RUST_LOG=debug cargo run --release --bin guidellm -- run ...
RUST_LOG=guidellm_backend=trace cargo run --release --bin guidellm -- run ...
```

Console flags:

- `--disable-console-interactive` (alias `--disable-progress`) keeps status log
  lines but removes the in-place progress bars.
- `--disable-console` (alias `--disable-console-outputs`) removes interactive
  progress and the final summary tables. Informational logs still follow
  `RUST_LOG`.

## Verify Your Changes

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

For quicker iteration:

```bash
cargo test --workspace --lib
cargo test -p guidellm-benchmark --test mock_e2e
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `401`, `404`, or a health-check failure before requests start | `validate_backend` defaults to `true` and probes `GET /health`. Set `validate_backend=false` only if the target server lacks that route. The Rust mock server provides it. |
| Tokenizer download fails | Use a reachable Hugging Face model or set `--tokenizer` to a local tokenizer path. The backend `model` does not have to be a real local model. |
| `Scenario '...' not found` | Built-in Python scenario names are not supported. Pass a `.json`, `.yaml`, or `.yml` file path. |
| `kind=plot ... cannot be generated` | Plot output is not implemented. Use HTML for visual reports or export with `kind=html`. |
| `guidellm preprocess` or `guidellm env` is unknown | Those Python commands are not implemented in this port. See the [comparison](python-comparison.md#commands-with-no-rust-counterpart). |
| A run never stops | Synthetic data is unbounded unless capped. Add `--constraint kind=max_requests,count=...` or `--constraint kind=max_duration,seconds=...`. |
| Outputs appear in the current directory | This port resolves relative output paths against the process working directory. Python additionally honors `GUIDELLM__DEFAULT_RESULTS_DIR`, which is not implemented here. |

## Next Steps

- [Python and Rust Behavior Comparison](python-comparison.md) for every command
  and the features that are missing or different.
- [`AGENTS.md`](../AGENTS.md) for the architecture and contribution rules.
- [`README.md`](../README.md) for the crate map and more examples.
