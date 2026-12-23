# shardmill

**shardmill** turns a raw pile of text into clean, deduplicated, tightly packed,
integrity-checked training data, and adds a few helpers that keep a training run
steady. It is built for independent developers and smaller AI labs who want a
deterministic, inspectable data pipeline without pulling in a large framework.

The Python package has no required third-party dependencies, the Rust crate is
pure standard library, and the policy decisions are written in SCRAWL so they can
be read and audited by a person.

## Why shardmill exists

Preparing training data is often where small teams lose the most time and compute:

- **Noisy data.** Scraped text carries boilerplate (cookie banners, footers),
  symbol soup, and tiny fragments. shardmill scores each document on length,
  alphabetic density, symbol ratio, repetition, and character entropy, trims
  leading and trailing boilerplate lines, and applies a deterministic keep/drop
  gate. An optional hygiene scrubber redacts email addresses and IPv4 addresses.
- **Duplicates.** Repeated and near-repeated documents waste training steps and
  can skew a model. shardmill removes exact duplicates (SHA-256 over normalized
  text) and near duplicates (MinHash signatures with LSH banding, confirmed by
  exact Jaccard similarity).
- **Padding waste.** Putting one document in each fixed-length block leaves most
  of the block as padding. shardmill packs several documents into each block
  (best-fit decreasing or greedy fit) and records document boundaries so
  attention never crosses from one document into another.
- **Fragile storage.** shardmill writes packed blocks as binary shards framed by
  the FLUX 2.1.0 protocol, with a manifest that records a SHA-256 for every shard
  and optional HMAC-SHA256 signing, so corruption or tampering is caught before
  training reads the data.
- **Unstable runs.** A training-loop simulation provides curriculum ordering,
  token-budget batching, gradient-accumulation planning, and a stability
  watchdog that skips loss/gradient spikes and backs off and recovers the
  learning-rate scale.


## What's New in v0.2.0

- **Real BPE tokenizers with Python/Rust ID parity:** Built-in deterministic byte-level BPE (\`BPETokenizer.builtin()\`), Hugging Face \`tokenizer.json\` loader, GPT-2 \`vocab.json\` + \`merges.txt\` loader, and from-scratch BPE trainer. Python and Rust produce identical token IDs.
- **Bounded-memory streaming, multi-core parallelism & resumable checkpoints:** \`run_streaming_pipeline\` / \`shardmill stream\` processes corpora larger than memory in deterministic chunks across CPU workers (identical shard SHA-256s regardless of worker count) with atomic JSON checkpoints for clean resume.
- **Expanded input formats:** `.jsonl`, `.txt`, `.gz` (`.jsonl.gz`, `.txt.gz`, `.warc.gz`), Common Crawl WARC/WET (`.warc`, `.wet`), and Parquet (`.parquet`; Python uses optional `pip install 'shardmill[parquet]'`, and `shardmill-rs` reads Parquet natively).
- **Stronger curation & data prep:** Zero-dependency language detection, Gopher/C4/strict quality presets, cross-document paragraph deduplication, semantic deduplication (zero-dep hashed projections or custom \`embed_fn\`), n-gram benchmark decontamination (\`decontaminate_documents\`), and deterministic temperature-scaled dataset mixing (\`mix_datasets\`).
- **7 packing strategies + multithreaded packing:** \`bfd\`, \`obfd\` (O(N log L) segment-tree BFD), \`ffd\`, \`greedy\`, \`bf\`, \`wf\`, and \`spfhp\` (Shortest-Pack-First Histogram Packing) with strict document-boundary isolation.
- **Trainer adapters:** PyTorch (\`ShardmillMapDataset\`, \`ShardmillIterableDataset\`, \`shardmill_collate_fn\`), Hugging Face TRL (\`to_trl_dataset\`, \`DataCollatorForShardmill\`), and Axolotl (\`export_axolotl_dataset\`).
- **Full Rust parity & 4th SCRAWL policy gate:** Bit-exact FLUX 2.1.0 binary shard reading/writing and training-loop helpers in Rust (verified Python ↔ Rust cross-language interop), plus \`scrawl/admission_v2_gate.scrawl\` (184/184 exhaustive 3-way Python/Rust/SCRAWL parity).

## Quickstart

### Python

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

shardmill curate corpus.jsonl -o curated.jsonl --scrub-hygiene
shardmill dedup curated.jsonl -o deduped.jsonl --threshold 0.8
shardmill pack deduped.jsonl --seq-len 2048 --strategy best_fit_decreasing
shardmill write-shards deduped.jsonl shards/ --seq-len 2048
shardmill inspect-shards shards/
shardmill train-plan --target-tokens 65536 --seq-len 2048 --micro-batch-size 4
```

Inputs are JSONL (one `{"text": ...}` object or string per line) or plain text
(one document per line). Library use:

```python
from shardmill import curate_corpus, deduplicate_documents, pack_sequences, simple_tokenize
from shardmill import write_flux_shards, simulate_training_loop

docs = ["...", "..."]
curated = curate_corpus(docs).kept_texts()
dedup = deduplicate_documents(curated)
texts = [curated[i] for i in dedup.kept_indices]
packed = pack_sequences([simple_tokenize(t) for t in texts], seq_len=2048)
write_flux_shards(packed.blocks, "shards/")
telemetry = simulate_training_loop(packed.blocks, naive_blocks_equiv=packed.stats.naive_blocks)
print(telemetry.wasted_flop_reduction_pct)
```

### Rust

```bash
cd rust
cargo build --release
./target/release/shardmill-rs curate ../corpus.jsonl -o curated.jsonl
./target/release/shardmill-rs dedup curated.jsonl
./target/release/shardmill-rs pack curated.jsonl --seq-len 2048
./target/release/shardmill-rs policy-check --gate curriculum 2 1 0 1
```

The Rust crate provides curation, deduplication, packing, and the policy gates,
plus a C ABI (`cdylib`) for the three policy gates. FLUX shard writing and the
training-loop helpers are Python-only in this release.

### SCRAWL

The three policy gates (curation, packing, curriculum) are written as SCRAWL
programs and compiled to compact `.syn` frames with the ROSETTA 1.5.0 toolchain
from SCRAWL-v1.1:

```bash
cargo install --locked --git https://github.com/ZodiacDog/SCRAWL-v1.1 --bin rosetta
python scrawl/check_scrawl.py --rust rust/target/release/shardmill-rs
```

The check compiles each program, round-trips its `.syn` frame, and compares every
possible input across SCRAWL, Python, and Rust (160 of 160 cases).

## Measured results

From `benchmarks/RESULTS.md`, measured 2026-12-22 20:40 CST on an Intel(R) Xeon(R)
Processor with Python 3.12.16 and rustc 1.85.1. The corpus is 2,800 synthetic documents generated from a fixed seed
(varied lengths, exact and near duplicates, boilerplate, and noise).

| Measure | Result |
| --- | --- |
| Curation throughput | Python 6,451 docs/s, Rust 8,504 docs/s (1.32x) |
| Dedup throughput | Python 426 docs/s, Rust 7,037 docs/s (16.52x) |
| Duplicate reduction | 14.97% (196 exact + 186 near of 2552 curated docs) |
| Packing utilization, seq_len 512 | best-fit decreasing 99.67%, greedy 98.55% (naive 27.73%) |
| Packing utilization, seq_len 2048 | best-fit decreasing 99.51%, greedy 99.51% (naive 7.11%) |
| Padding reduction vs naive | 99.44% to 99.96% |
| FLUX compressed shards vs JSONL | 86.43% smaller (534,762 vs 3,940,750 bytes) |
| FLUX uncompressed shards vs JSONL | 33.71% smaller |
| Wasted-FLOP reduction in training simulation | 99.96% |

Reproduce with:

```bash
cargo build --release --manifest-path rust/Cargo.toml
.venv/bin/python benchmarks/bench_shardmill.py --markdown benchmarks/RESULTS.md
```

These are synthetic-corpus measurements on one machine; real data and hardware
will give different numbers.

### v0.2.0 head-to-head (corrected)

Measured Dec 23, 2026 by `benchmarks/bench_head_to_head.py` on 5,850 documents
built from 31 public-domain Project Gutenberg books (5,000 original, plus 400
injected exact duplicates, 250 near duplicates, and 200 boilerplate documents),
`seq_len = 2048`, CPU-only host with 8 logical CPUs. Full tables are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md). These replace the earlier
synthetic-corpus head-to-head numbers.

| Comparison | Result |
| --- | --- |
| Length-only packing, `simple_tokenize` lengths (obfd) | SeqPacker 0.1.3: 0.841 ms; shardmill `pack_lengths` from Python (Rust core): 1.490 ms; pure Python: 32.307 ms; all give 1,026 blocks |
| Length-only packing, GPT-2 lengths (obfd) | SeqPacker 0.1.3: 0.868 ms; shardmill `pack_lengths` from Python (Rust core): 1.524 ms; pure Python: 31.570 ms; all give 1,165 blocks |
| Full packed blocks, shardmill Python obfd | 191.486 ms (`simple_tokenize`), 192.002 ms (GPT-2), 96.07% and 96.11% utilization |
| Gopher-style filtering | shardmill Python `gopher`: 2,667.90 ms; datatrove 0.10.1: 19,504.13 ms; decisions agree on 77.47% of documents because of different word splitting |
| Deduplication | shardmill-rs exact + near: 877.13 ms, kept 5,024; shardmill Python: 27,256.41 ms; Dolma 1.0.8 exact only: 5,251.15 ms, 597 tagged; datatrove 0.10.1 exact only: 502.38 ms, 597 removed |
| NeMo Curator 1.4.0 on CPU | word-count filter pipeline: 9,484.47 ms including Ray startup; its deduplication needs cuDF/GPU and was not run |

SeqPacker is faster than shardmill's Python-callable length-only packing.
Dolma and datatrove deduplicate exactly only, while shardmill also removes
near duplicates, so those dedup timings are not equal-work comparisons.

## Command overview

| Command | Python | Rust | Purpose |
| --- | :---: | :---: | --- |
| `curate` | yes | yes | Quality scoring, boilerplate trimming, optional email/IP redaction |
| `dedup` | yes | yes | Exact SHA-256 + MinHash LSH near-duplicate removal |
| `pack` | yes | yes | Zero-waste packing with boundary metadata |
| `write-shards` / `inspect-shards` | yes | no | Write and verify FLUX 2.1.0 binary shards |
| `train-plan` | yes | no | Gradient accumulation for a token budget |
| `bench` | yes | yes | Quick synthetic end-to-end timing |
| `policy-check` | no | yes | Evaluate or exhaustively check the policy gates |

## Component lineage

shardmill builds on earlier work from ML Innovations Research Lab:

| Lab project | What shardmill draws from it |
| --- | --- |
| [FLUX](https://github.com/ZodiacDog/FLUX) | FLUX 2.1.0 `flux_protocol` (vendored, Apache-2.0) frames every binary shard, with CRC-32 and optional HMAC-SHA256 |
| [SCRAWL-v1.1](https://github.com/ZodiacDog/SCRAWL-v1.1) | SCRAWL 1.5.0 policy programs and compiled `.syn` frames for the curation, packing, and curriculum gates |
| [CadenceGate](https://github.com/ZodiacDog/CadenceGate) | Deterministic, auditable policy-gate pattern used by the SCRAWL gates |
| [BUCKSTOP](https://github.com/ZodiacDog/BUCKSTOP) | Deterministic policy gating pattern carried into the curriculum gate |
| [KEYSTONE13](https://github.com/ZodiacDog/KEYSTONE13) | Rolling median/MAD drift detection used by the stability watchdog; three-layer Python/Rust/SCRAWL parity model |
| [BigFoot](https://github.com/ZodiacDog/BigFoot) | Python + pure-std Rust + SCRAWL layout, vendored FLUX pattern, and the pinned-ROSETTA CI pattern |
| [Code-Cleaner](https://github.com/ZodiacDog/Code-Cleaner) | Discipline of small, verified, lint-clean modules across Python, Rust, and SCRAWL |

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): pipeline, three-way parity model, FLUX shard format and integrity model
- [docs/TRAINING_LOOP.md](docs/TRAINING_LOOP.md): boundary isolation, curriculum gating, stability watchdog, checkpointable streams
- [benchmarks/RESULTS.md](benchmarks/RESULTS.md): full measured benchmark output
- [scrawl/README.md](scrawl/README.md): SCRAWL policy programs

## Development

```bash
pip install -e ".[dev]"
ruff check shardmill tests benchmarks scrawl
pytest -v
cd rust && cargo test && cargo clippy --all-targets -- -D warnings
```

## License

shardmill is released under the [MIT License](LICENSE). The vendored FLUX 2.1.0
`flux_protocol` is licensed under Apache-2.0; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributors

- **Michael L. McKnight (ML)**, ML Innovations Research Lab (ml.innovations.research.lab@gmail.com): author and lead
- **Korg** (AI assistant, Grok Bot): contributor
