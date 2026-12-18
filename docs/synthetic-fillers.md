# Choosing a Synthetic Prompt Filler

Rust GuideLLM can synthesize prompt text four ways: `zipf`, `faker`, `debug`,
or `corpus`. They produce very different workloads, so the choice affects
tokenization, prefix-cache behavior, and the latency and throughput you
measure.

Python GuideLLM has only one option: seeded `Faker.text()` lorem. Rust exposes
that as `filler=faker` and adds three local alternatives. This guide explains
which filler to choose for common goals.

For the broader implementation comparison, see
[Python and Rust Behavior Comparison](python-comparison.md).

## Quick choice

| If your goal is... | Use | Why |
| --- | --- | --- |
| A performance comparison against Python GuideLLM | `faker` | Python always uses Faker lorem; this is the closest workload match. |
| Everyday Rust benchmarking with minimal setup | `zipf` (default) | Fast, varied text with no external file. |
| Realistic text with a controlled vocabulary | `corpus` | Replays a local text file in word order. |
| Validating request plumbing, token counts, or the scheduler | `debug` | Cheapest construction and exact counts, but degenerate text. |

**Rule of thumb:** hold the filler fixed across any set of runs you intend to
compare. Changing the filler changes the prompt payload, so metrics from
different fillers are not directly comparable.

## At a glance

| Filler | Text style | Relative cost | Extra input | Python counterpart |
| --- | --- | --- | --- | --- |
| `zipf` | Space-separated common English words | Low, amortized | None | None |
| `faker` | Seeded `en_US` lorem, sentences and paragraphs | High | None | Yes, Python's only filler |
| `debug` | Unique prefix plus one repeated pad token | Minimal | None | None |
| `corpus` | Words in file order, wrapping at the end | Low, amortized | `filler_path` | None |

## Performance testing against Python GuideLLM

**Use `filler=faker` when the goal is to compare performance with the Python
implementation.**

Python's synthetic text generator always fills prompts with seeded
`Faker.text()` lorem. If a Rust run uses the default `zipf` filler instead, the
prompts differ in vocabulary, punctuation, sentence structure, and length
distribution. Those differences change tokenization and prefix-cache behavior,
so any latency, throughput, or time-to-first-token comparison is no longer
apples-to-apples.

`filler=faker` is the closest available match:

- It reproduces Python's `Faker.text()` output for the `en_US` provider,
  including the word, sentence, and paragraph branches.
- It uses the same character budgets as Python: `int(count * 5 * 1.5 *
  attempt)` for synthetic text and `max(count * 8 * attempt, 5)` for trace
  replay.
- It uses a CPython-compatible Mersenne Twister, so a given Faker seed produces
  the same lorem text as Python.

Example:

```bash
./target/release/guidellm run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions" \
  --tokenizer "kind=huggingface_auto,model=Qwen/Qwen3-0.6B" \
  --profile "kind=synchronous" \
  --constraint "kind=max_requests,count=15" \
  --data '{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"filler":"faker"}'
```

Also keep the rest of the workload matched: backend and served model,
tokenizer, profile, constraints, `--seed`, prompt/output token settings, turns,
and branches. Changing one of those can matter more than the filler.

Two caveats remain even with `filler=faker`:

- Rust and Python derive per-graph Faker seeds differently (see
  [Seeding and reproducibility](#seeding-and-reproducibility)), so the same
  `--seed` does not guarantee identical prompt strings.
- Both implementations decode generated token ids before sending the prompt. A
  tokenizer that does not round-trip `encode(decode(ids))` exactly can still
  report slightly different server-side token counts.

Treat a Rust-vs-Python run with `filler=faker` as a comparison of the same kind
of workload, not as byte-identical input. Do not use `zipf`, `debug`, or
`corpus` for that comparison.

## Configuration

`filler` and `filler_path` are accepted on synthetic text and trace data:

| Field | Meaning |
| --- | --- |
| `filler` | `zipf`, `faker`, `debug`, or `corpus`. Omitted means `zipf`. |
| `filler_path` | Text file used only by `filler=corpus`. |

Validation rules:

- `filler=corpus` requires a non-empty `filler_path`.
- `filler_path` is rejected for `zipf`, `faker`, and `debug`.
- Unknown filler names fail to deserialize.

The default `zipf` value is omitted when configs are serialized. Non-default
values serialize as `filler: faker`, `filler: debug`, or `filler: corpus`.

### Synthetic text

```bash
--data '{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"filler":"faker"}'
```

Corpus needs an explicit path, so prefer JSON data arguments:

```bash
--data '{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"filler":"corpus","filler_path":"shakespere.txt"}'
```

### Trace replay

The same fields are accepted at the top level of trace data configs:

```bash
--data '{"kind":"weka","source":{"kind":"json_file","path":"weka.jsonl"},"filler":"debug"}'
```

For trace formats, the filler supplies content only where the trace does not
already carry prompts:

- `trace_synthetic` generates prompt text at the recorded input-token count.
- `mooncake` and `weka` generate hash-id token blocks. Repeated hash IDs reuse
  blocks, and new blocks must differ from sibling blocks.
- WEKA tool-response bodies sized by `tool_response_tokens` use the same filler.
- `otel` keeps the messages recorded in its spans and does not use the filler.

## Filler behavior and tradeoffs

### `zipf` (default)

Samples words from a bundled list of common lowercase English words using Zipf
rank weights, where rank `r` has weight `1/r`. The words are joined with spaces
and encoded in chunks of 512.

- Fast and self-contained: no external file or repeat generation loop.
- Plain words only: no punctuation, capitalization, or sentence structure.
- The default choice for general Rust benchmarks where exact Python parity is
  not required.
- Because it is the default, identical Rust and Python flags send different
  prompt text. Use `filler=faker` for Python comparisons.

### `faker`

Reproduces Python's seeded `Faker.text()` for the `en_US` provider.

- Closest match to Python GuideLLM prompt text and the right choice for
  cross-implementation performance testing.
- Most expensive filler: it generates lorem and encodes it repeatedly until the
  encoding covers the requested token count, up to 32 attempts.
- Python loops without a bound in this situation; Rust returns an error after
  32 attempts rather than spinning forever.

### `debug`

Encodes a unique prefix, then fills the rest of the prompt with one repeated
pad token. The pad id is the first token of `" tok"`, falling back to the last
prefix token or id 0.

- Cheapest filler and exact by construction.
- Intentionally repetitive text can behave very differently on prefix caching,
  tokenizer compression, and model attention.
- Use it to validate request plumbing, token accounting, and scheduler
  behavior, not to estimate production latency or throughput.

### `corpus`

Reads `filler_path` as UTF-8 text, splits it on whitespace, and walks the words
in file order, wrapping at the end. Words are encoded in chunks of 512.

- Useful when prompts should look realistic while staying local and
  deterministic, such as controlled-vocabulary prefix-cache experiments.
- The file must exist and contain at least one word; the whole file is read
  into memory.
- Reseeding mixes the seed before choosing the starting word, so consecutive
  graph seeds do not all start in the same passage.

## Exact token counts

Every filler returns exactly the requested number of token ids; the text is
then decoded from those ids. The shared path:

1. Encode the caller's unique prefix.
2. If the prefix already has at least the requested count, truncate and stop.
3. Otherwise draw the remaining ids from the selected filler.
4. Truncate any overshoot.

Synthetic text uses unique prefixes per turn and branch, so prompts stay
distinct even though all turns share one filler sequence. Trace replay usually
passes an empty prefix; hash-id blocks reuse token blocks per hash ID and retry
when a new block would duplicate a sibling.

The count is exact at the token-id level. Because the benchmark sends the
decoded text, a tokenizer whose `encode(decode(ids))` is not idempotent can
still produce a slightly different server-side count. This matches Python's
decode-then-send model.

## Seeding and reproducibility

- `--seed` supplies the base seed, normally as `kind=static,value=N`.
- Each synthetic graph increments an iteration counter. The filler is reseeded
  with `seed + iteration - 1`, and token-count samplers use nearby derived
  seeds.
- Each trace copy is seeded with its copy salt, so copies differ but remain
  reproducible.
- Within a graph, all turns draw from one filler sequence; unique prefixes make
  the turns distinct.
- Changing the filler, `filler_path`, seed, or the number of preceding graphs
  changes later prompt text.

Python derives independent random streams with `numpy.random.SeedSequence`
(`derive_seed`), while Rust's synthetic generator uses arithmetic offsets. Both
are reproducible within their own implementation and seed, but they are not
cross-implementation prompt generators. This is why `filler=faker` gives
matching style and budgets, not guaranteed identical strings.

## Portability between Rust and Python

- Python's data argument models are strict (`extra="forbid"`) and have no
  `filler` or `filler_path` fields. A Rust-generated config with a non-default
  filler is not accepted by Python's `--config` or `--data` parsing.
- The default `zipf` is omitted during serialization, so default Rust configs
  keep the Python config shape.
- For behavior comparisons, use `filler=faker`; for config portability, leave
  the filler at its default or avoid feeding Rust-only fields to Python.

## Implementation reference

| Path | Role |
| --- | --- |
| `crates/guidellm-config/src/args.rs` | `FillerKind`, `filler` / `filler_path` fields, validation |
| `crates/guidellm-data/src/filler/mod.rs` | `Filler` trait and `open_filler` factory |
| `crates/guidellm-data/src/filler/buffer.rs` | Chunked 512-word encoding and prefix-then-fill logic |
| `crates/guidellm-data/src/filler/zipf.rs` | English word list and Zipf sampling |
| `crates/guidellm-data/src/filler/faker.rs` | `Faker.text()` reproduction and character budgets |
| `crates/guidellm-data/src/filler/pyrandom.rs` | CPython-compatible Mersenne Twister |
| `crates/guidellm-data/src/filler/debug.rs` | Prefix plus repeated pad token |
| `crates/guidellm-data/src/filler/corpus.rs` | File-order words with seed-mixed starting offset |
| `crates/guidellm-data/src/synthetic.rs` | Synthetic turns, unique prefixes, tool responses |
| `crates/guidellm-data/src/trace/formats.rs` | Trace prompt text and hash-block builders |
| `crates/guidellm-data/src/trace/prompt.rs` | Hash-id block reuse, sibling deduplication, copy reseeding |

Tests covering exact counts, Faker parity, reseeding, corpus spread, and debug
pad structure:

```bash
cargo test -p guidellm-data --lib filler
```

Configuration validation and trace integration:

```bash
cargo test -p guidellm-config corpus_filler_path_is_required
cargo test -p guidellm-data --test trace_replay weka_debug_filler_hash_blocks_differ
```
