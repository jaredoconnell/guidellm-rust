# GuideLLM Rust

Agent/contributor constraints: see [`AGENTS.md`](AGENTS.md).

High-performance Rust reimplementation of [GuideLLM](https://github.com/vllm-project/guidellm) benchmarking for OpenAI-compatible inference servers.

## Documentation

- [Getting Started](docs/getting-started.md)
- [Python and Rust Behavior Comparison](docs/python-comparison.md)
- [Choosing a Synthetic Prompt Filler](docs/synthetic-fillers.md)

## Status

Prototype focused on:

- `guidellm run` / `guidellm export`
- Backends: `openai_http` (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/pooling`, `/v1/audio/transcriptions`, `/v1/audio/translations`)
- Profiles: `synchronous`, `concurrent`, `users`, `throughput`, `constant`/`async`, `poisson`, `replay`, `sweep`, `goodput`, `knee`
- Constraints: `max_requests`, `min_requests`, `max_duration`, `max_errors`, `max_error_rate`, `max_global_error_rate`, `over_saturation`
- Data: `synthetic_text` conversation DAGs (including branches), `json_file`, `parquet_file`, `text_file`, `csv_file`, `arrow_file`, `tar_file`, `db_file`, `huggingface`, `trace_synthetic`
- Outputs: JSON, YAML, CSV, and HTML (Python schema v2 compatible)
- Cancel-safe streaming token accounting via vLLM `continuous_usage_stats`

## Build

```bash
cargo build --release -p guidellm-cli
```

Binary: `target/release/guidellm`

## Tests

Library unit tests live in each crate's `src/` modules. End-to-end runs are `guidellm-benchmark`'s `mock_e2e` target: the benchmark pipeline against the built-in mock server, stopped by request counts and injected HTTP failures rather than timers.

```bash
# Unit tests only
cargo test --workspace --lib

# End-to-end mock-server runs only
cargo test -p guidellm-benchmark --test mock_e2e

# Unit tests, other integration tests, and end-to-end
cargo test --workspace
```

## Example

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,validate_backend=false,model=Qwen/Qwen3-0.6B" \
  --tokenizer "kind=huggingface_auto,model=Qwen/Qwen3-0.6B" \
  --profile "kind=synchronous" \
  --constraint "kind=max_requests,count=15" \
  --constraint "kind=max_duration,seconds=20" \
  --data '{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"turns":10,"branches":[{"at_turn":3,"turns":4,"merge_after":3}]}'
```

Logs use the `RUST_LOG` / `tracing` filter (default `info`). During a run, status lines are emitted about once per second at **info** level with cumulative and recent-window **req/s**, **out tok/s**, and **in tok/s**.

### Users profile

`--profile kind=users,users=N` simulates `N` users, each holding one dataset
conversation (session) at a time. A user's slot stays bound to its session: it
waits out the dataset's `requeue_delay` between turns and only starts a new
conversation when the current one finishes. Use it to answer "how many
concurrent users can this server support?".

Think time comes from the data, not the profile. With synthetic data, the
`delay*` options define it:

```bash
cargo run --release --bin guidellm -- run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,validate_backend=false" \
  --profile "kind=users,users=10,rampup_duration=10" \
  --constraint "kind=max_requests,count=100" \
  --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128,turns=5,delay=5"
```

- `rampup_duration` staggers only the first turn of each new session; follow-up
  turns are not ramped.
- Delay gates turns *within* a conversation. Single-turn data has no between-turn
  gap, so users behaves like `concurrent`. Multi-turn trace formats derive each
  parent turn's `requeue_delay` from the recorded timestamps and durations by
  default, so a users run over a multi-turn trace is paced by the trace's gaps;
  disable derivation with `calculate_requeue_delay=false` in `--data`. The
  `replay` profile ignores the derived delay and uses its own trace-timestamp
  scheduling.
- Request slots are shared among sessions; a branched conversation can occupy
  several request slots while holding one user slot.
- Multiple counts use the same form as Python: `--profile kind=users` plus
  `--override profile.users 10,20,30` runs one strategy per user count. A
  `stopping_scope=all` constraint skips the remaining counts, so list them in
  ascending order.
- Aggregate dispatch-delay/scheduled-latency distributions are not applicable
  to users (requests target the benchmark start), so they are omitted; think
  time shows up as the gap between a response and the next turn's dispatch.

### Console output (Python comparison)

By default `run` prints console tables and writes **JSON + CSV** files. Tables use the same titles as Python GuideLLM:

- `Run Summary Info`
- `Request Token Statistics (Completed Requests)`
- `Request Latency Statistics (Completed Requests)`
- `Server Throughput Statistics (All Requests)`

Re-print a saved report and re-export it (Python or Rust JSON/YAML). Like
upstream Python, `export` defaults to console, JSON, HTML, and CSV outputs:

```bash
./target/release/guidellm export benchmarks.json
# console only:
./target/release/guidellm export benchmarks.json --output kind=console
```

### Developer tools

`trace-load-timing` is a developer-only diagnostic that times trace dataset
loading against graph construction:

```bash
cargo run --release -p guidellm-cli --bin trace-load-timing -- \
  --data 'kind=weka,source.kind=huggingface,source.source=semianalysisai/cc-traces-weka-no-subagents-051226' \
  --tokenizer 'kind=huggingface_auto,model=Qwen/Qwen3-0.6B'
```

## Workspace crates

| Crate | Role |
|---|---|
| `guidellm-cli` | Binary entrypoint |
| `guidellm-config` | ArgString, scenarios, overrides |
| `guidellm-schemas` | Requests, graphs, metrics |
| `guidellm-tokenizer` | Hugging Face `tokenizers` + `hf-hub` |
| `guidellm-data` | Synthetic DAG generation |
| `guidellm-backend` | OpenAI HTTP + SSE |
| `guidellm-scheduler` | Tokio sync/concurrent + DAG exec |
| `guidellm-benchmark` | Orchestration |
| `guidellm-report` | Shared JSON/YAML IO |
| `guidellm-mock-server` | OpenAI-compatible mock HTTP server |


## License

Dual licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.
