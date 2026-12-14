# AGENTS.md

This file provides agents and LLMs with guidance on development practices within this GuideLLM Rust port.

> **NOTE TO AI**: This file is human maintained and **SHALL NOT** be edited by agents or any LLM except to update the crate list.

> **NOTE TO HUMANS**: This file should be kept brief as it is loaded into every AI context.

## Project purpose & reference

This workspace is a Rust reimplementation of GuideLLM benchmarking for OpenAI-compatible inference servers.

- Behavioral source of truth: [vllm-project/guidellm](https://github.com/vllm-project/guidellm)
- Prefer matching upstream CLI shapes (ArgString, `--override`) and report schema where this port already does
- Optional local Python checkout for side-by-side comparison: relative sibling such as `../guidellm` or `../guidellm_clean` (convenience only; GitHub is canonical)

Feature scope for a given task is decided by the human, not by this file.

## Architectural decisions

How this port is built (do not reopen without asking):

- Single-process multi-threaded Tokio (not multi-process workers)
- Binary name `guidellm`; The CLI should be identical to the Python implementation such that identical commands do the same thing.
- HTTP client: `reqwest`; tokenizer: Hugging Face `tokenizers` + `hf-hub`
- Console summary tables always printed at end of `run` (Python finalize parity); live progress is an in-place console (logs print above the bars). Interval status logs remain for non-TTY runs
- Keep CLI ArgString / `--override` semantics aligned with upstream GuideLLM
- The output formats should be identical between the Python and Rust implementations, and should be cross-importable for the `export` command.

## Workspace crates

| Crate | Role |
|---|---|
| `crates/guidellm-cli` | Binary entrypoint |
| `crates/guidellm-config` | ArgString, scenarios, overrides |
| `crates/guidellm-schemas` | Requests, graphs, metrics |
| `crates/guidellm-audio` | Pure-Rust audio synthesis, PCM/WAV layout, codecs |
| `crates/guidellm-tokenizer` | Hugging Face `tokenizers` + `hf-hub` |
| `crates/guidellm-data` | Synthetic DAG generation |
| `crates/guidellm-backend` | OpenAI HTTP + SSE |
| `crates/guidellm-scheduler` | Tokio sync/concurrent + DAG exec |
| `crates/guidellm-benchmark` | Orchestration |
| `crates/guidellm-report` | Shared JSON/YAML IO |
| `crates/guidellm-mock-server` | OpenAI-compatible mock HTTP server |

## Development commands

```bash
# Workspace tests
cargo test --workspace

# Format / lint
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings

# Release binary
cargo build --release -p guidellm-cli
./target/release/guidellm run ...
./target/release/guidellm export benchmarks.json
```

Logs use `RUST_LOG` / `tracing` (default `info`).

## Quality standards

### Test requirements

- **IMPORTANT**: Every test written by AI must include `## WRITTEN BY AI ##` at the end of its docstring (or module/test doc comment), on its own line.

### Quality requirements

- Rust code must pass `cargo fmt` and `cargo clippy`
- Tests must pass (`cargo test --workspace`) before considering work done
- **Do not** add new crate dependencies without explicit human permission

### Style requirements

- All imports **SHALL** be at the top of the file
- **DO NOT** use speculative reflective field access; fix types properly

### Design requirements

- Only touch sections of code that need to be changed for the given task
- When handling variant-specific logic, encapsulate it (enums/traits/impls) rather than leaking if/else into generic callers
- Implementations must fully encapsulate unique logic; that logic must not leak into caller code paths

### Rust-specific requirements

#### 1. Error Handling & Panics
- **No In-Production Panics:** Do NOT use `.unwrap()`, `.expect()`, or `panic!()` in non-test code. If doing so would be necessary to prevent over-engineering a solution, prefer `.expect()` over `unwrap()`.
- **Explicit Errors:** Use `thiserror` for library/domain crate error enums and `anyhow` for top-level application binaries/CLI tasks.

#### 2. Ownership & Memory Management
- **Type Signatures First:** Prefer borrowing (`&str`, `&[T]`) in function arguments over taking owned types (`String`, `Vec<T>`) unless ownership transfer is required.
- **Avoid Over-Cloning:** Do NOT resolve borrow-checker issues by arbitrarily adding `.clone()` or wrapping types in `Arc<Mutex<T>>`. If ownership is unclear, ask to refine the module architecture first.

#### 3. Execution & Verification Workflow
- **Incremental Verification:** Before writing full implementations, scaffold types and functions using `todo!()` and verify with `cargo check`.
- **Linting & Testing:** Run `cargo check` and `cargo clippy` after implementing each milestone before declaring a task complete.

## Interop tips

- Reports used with extract scripts should include `benchmarks[].requests.{successful,errored,incomplete}`
- Console tables share upstream titles: `Run Summary Info`, `Request Token Statistics (Completed Requests)`, `Request Latency Statistics (Completed Requests)`, `Server Throughput Statistics (All Requests)`

## Example benchmarks

Requires an active model server. Put `timeout=` / `timeout_connect=` inside the `--backend` quoted string.

```bash
# Synchronous multiturn DAG
./target/release/guidellm run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,validate_backend=false,model=Qwen/Qwen3-0.6B" \
  --tokenizer "kind=huggingface_auto,model=Qwen/Qwen3-0.6B" \
  --profile "kind=synchronous" \
  --constraint "kind=max_requests,count=15" \
  --constraint "kind=max_duration,seconds=20" \
  --data '{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"turns":10,"branches":[{"at_turn":3,"turns":4,"merge_after":3}]}'

# Concurrent sweep (bare constraint + overrides; duration seconds start at 60, not 0)
./target/release/guidellm run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,timeout=30,timeout_connect=10" \
  --profile "kind=concurrent" \
  --data '{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}' \
  --constraint "kind=max_duration" \
  --override "profile.streams" "1,5,25,50,75,100,200,300,500,1000,2000,3000" \
  --override "constraints[0].seconds" "60,120,120,240,240,300,300,400,400,600,900,1200"

# Re-print a saved report
./target/release/guidellm export benchmarks.json
```

## Resources

- **Upstream GuideLLM (Python)**: https://github.com/vllm-project/guidellm
- **Documentation**: https://github.com/vllm-project/guidellm/tree/main/docs
- **Issues**: https://github.com/vllm-project/guidellm/issues
- **This workspace**: relative paths under `crates/` (see Workspace crates)
