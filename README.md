# GuideLLM Rust

Agent/contributor constraints: see [`AGENTS.md`](AGENTS.md).

High-performance Rust reimplementation of [GuideLLM](https://github.com/vllm-project/guidellm) benchmarking for OpenAI-compatible inference servers.

This is a mainly AI generated prototype to inform the direction of the Python implementation of GuideLLM.

The goal is that you should be able to run the exact command (minus the differing prefix) for a large subset of the commands found in GuideLLM Python.

This project is currently experimental and unsupported.

## Documentation

- [Getting Started](docs/getting-started.md)
- [Python and Rust Behavior Comparison](docs/python-comparison.md)
- [Choosing a Synthetic Prompt Filler](docs/synthetic-fillers.md)

For the most part you can use the Python docs for this version, as parity is one of the top goals. If you find a discrepancy, file a new issue in this repo.

## Status

Prototype focused on:

- `guidellm run` / `guidellm export`
- Backends: `openai_http` (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/pooling`, `/v1/audio/transcriptions`, `/v1/audio/translations`)
- Profiles: `synchronous`, `concurrent`, `users`, `throughput`, `constant`/`async`, `poisson`, `replay`, `sweep`, `goodput`, `knee`
- Constraints: `max_requests`, `min_requests`, `max_duration`, `max_errors`, `max_error_rate`, `max_global_error_rate`, `over_saturation`
- Data: `synthetic_text` conversation DAGs (including branches), `json_file`, `parquet_file`, `text_file`, `csv_file`, `arrow_file`, `tar_file`, `db_file`, `huggingface`, `trace_synthetic`
- Outputs: JSON, YAML, CSV, and HTML (Python schema v2 compatible)
- Cancel-safe streaming token accounting via vLLM `continuous_usage_stats`

## Performance

This project is much snappier than the Python version, with very quick startup times, and much faster synthetic data generation.
However, the performance hasn't been validated on a large cluster as of the time of this message.

## Build

```bash
cargo build --release -p guidellm-cli
```

Binary: `target/release/guidellm`

Note: I recommend using `cargo run` when developing because it guarantees that the binary you're using is up to date and not stale.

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
