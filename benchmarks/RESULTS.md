# shardmill benchmark results

Measured 2026-12-22 20:40 CST by `benchmarks/bench_shardmill.py` (shardmill 0.1.0).

## Environment

- CPU: Intel(R) Xeon(R) Processor (8 logical CPUs)
- OS: Linux 6.12.115+ (x86_64)
- Python: 3.12.16
- Rust: rustc 1.85.1 (4eb161250 2025-03-15) (built from a source tarball)
- Corpus: 2800 synthetic documents, seed 20261222 (boilerplate: 113, exact duplicate: 200, near duplicate: 200, noise: 178, normal: 2068, short: 41)
- Timing: median of 5 runs. Python stages are timed in-process; Rust stages are timed through the `shardmill-rs` CLI, so Rust times include process startup and file I/O.

## Curation

| Implementation | Time (s) | Docs/sec |
| --- | ---: | ---: |
| Python | 0.4341 | 6,451 |
| Rust (shardmill-rs) | 0.3293 | 8,504 |

Rust speedup: **1.32x**. Kept 2552 of 2800 documents (248 dropped: boilerplate 109, low_quality 98, too_short 41). Python/Rust summaries identical: yes.

## Exact + near deduplication

| Implementation | Time (s) | Docs/sec |
| --- | ---: | ---: |
| Python | 5.9907 | 426 |
| Rust (shardmill-rs) | 0.3627 | 7,037 |

Rust speedup: **16.52x**. Input 2552 curated documents; kept 2170; removed 196 exact and 186 near duplicates (**14.97%** reduction). Python/Rust summaries identical: yes.

## Zero-waste packing

Input: 2170 deduplicated documents, 315,878 tokens (Python `simple_tokenize`).

| seq_len | Strategy | Blocks | Naive blocks | Utilization | Naive utilization | Padding reduction | Python tokens/sec | Rust CLI tokens/sec (incl. tokenize + I/O) | Parity |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 | best_fit_decreasing | 619 | 2225 | 99.67% | 27.73% | 99.87% | 3,882,059 | 1,917,151 | yes |
| 512 | greedy_fit | 626 | 2225 | 98.55% | 27.73% | 99.44% | 4,507,692 | 1,865,431 | yes |
| 2048 | best_fit_decreasing | 155 | 2170 | 99.51% | 7.11% | 99.96% | 7,481,761 | 1,904,253 | yes |
| 2048 | greedy_fit | 155 | 2170 | 99.51% | 7.11% | 99.96% | 8,121,118 | 1,916,352 | yes |

Naive padding means one document per block, padded to `seq_len`. The Rust CLI also reads and tokenizes the JSONL input, so its tokens/sec is not directly comparable to in-process Python packing.

## FLUX 2.1.0 shards vs JSONL

Packed blocks (seq_len 2048): 155. JSONL of the same blocks: 3,940,750 bytes; gzip -6 JSONL: 564,753 bytes (85.67% smaller than JSONL).

| FLUX variant | Shards | Bytes | Size vs JSONL | Reduction vs JSONL | Size vs gzip JSONL | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| uncompressed, unsigned | 3 | 2,612,171 | 66.29% | 33.71% | 462.53% | yes |
| uncompressed, signed | 3 | 2,612,267 | 66.29% | 33.71% | 462.55% | yes |
| compressed, unsigned | 3 | 534,762 | 13.57% | 86.43% | 94.69% | yes |
| compressed, signed | 3 | 534,858 | 13.57% | 86.43% | 94.71% | yes |

## Training-loop simulation

- Packed blocks: 155 vs naive padded blocks: 2170.
- Effective token utilization: 99.51%.
- Wasted-FLOP reduction vs naive padding (passing `packing_result.stats.naive_blocks`): **99.96%**.
- Default smooth loss curve: 0 steps skipped, 0 LR backoffs.
- Spike run: 3 injected loss/gradient spikes; 3 steps skipped, 152 executed, 3 LR backoffs.

| Spike step | Reason | Skipped | LR scale after | Recovered to 1.0 at step | Steps to recover |
| ---: | --- | --- | ---: | ---: | ---: |
| 39 | mad_spike | yes | 0.5 | 54 | 15 |
| 78 | mad_spike | yes | 0.5 | 93 | 15 |
| 117 | mad_spike | yes | 0.5 | 132 | 15 |

These numbers come from a synthetic corpus on one machine. Real corpora, tokenizers, and hardware will give different throughput and reduction figures.


---

## v0.2.0 Head-to-Head Benchmark (Dec 23, 2026)

Measured by \`benchmarks/bench_head_to_head.py\` on the exact same 5,000-document mixed-quality corpus (794,635 tokens, \`seq_len = 2048\`, seed 42, containing 10% exact duplicates, 8% near duplicates, and 7% boilerplate/noise).

- **Host:** Linux 6.12.115+ x86_64, 8 logical CPUs, 15 GiB RAM, **CPU-only (no NVIDIA GPU / CUDA)**
- **Tools run:** \`shardmill 0.2.0\` (Python + \`shardmill-rs\` Rust CLI), \`SeqPacker 0.1.3\`, \`datatrove 0.11.0\`, \`Dolma 1.2.1\`
- **NeMo Curator:** **Not run.** This host has no NVIDIA GPU / CUDA / RAPIDS cuDF runtime, which NeMo Curator's core GPU-accelerated curation and fuzzy deduplication pipelines require.

### Sequence packing (5,000 sequences, 794,635 tokens, seq_len=2048)

| Tool | Time (ms) | Seqs/sec | Packed blocks | Utilization | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| shardmill 0.2.0 (Python, \`obfd\`) | 119.83 | 41,726 | 389 | 99.7443% | Materializes full tokens, \`doc_ids\`, \`cu_seqlens\`, \`loss_mask\`, boundaries |
| shardmill 0.2.0 (Python, \`spfhp\`) | 184.27 | 27,134 | 389 | 99.7443% | Materializes full tokens, \`doc_ids\`, \`cu_seqlens\`, \`loss_mask\`, boundaries |
| shardmill-rs 0.2.0 (Rust CLI, \`obfd\`) | 327.11 | 15,286 | 389 | 99.7443% | End-to-end process: JSONL read + tokenize + pack + boundary metadata |
| shardmill-rs 0.2.0 (Rust CLI, \`spfhp\`) | 319.64 | 15,643 | 389 | 99.7443% | End-to-end process: JSONL read + tokenize + pack + boundary metadata |
| SeqPacker 0.1.3 (Rust/PyO3, \`obfd\`) | 91.65 | 54,557 | 389 | 99.7443% | Integer lengths only (no token/mask/boundary array materialization) |
| SeqPacker 0.1.3 (Rust/PyO3, \`ffd\`) | 0.54 | 9,242,708 | 389 | 99.7443% | Integer lengths only (no token/mask/boundary array materialization) |

### Curation & quality filtering (5,000 documents)

| Tool | Time (ms) | Docs/sec | Kept | Notes |
| --- | ---: | ---: | ---: | --- |
| shardmill-rs 0.2.0 (Rust CLI, default) | 518.49 | 9,643 | 4,568 | End-to-end process: JSONL read + curate + SCRAWL gate (**16.0x vs datatrove**) |
| shardmill 0.2.0 (Python, default) | 771.34 | 6,482 | 4,568 | Boilerplate trim + quality score + SCRAWL gate (**10.7x vs datatrove**) |
| shardmill 0.2.0 (Python, \`gopher\` preset) | 1,124.56 | 4,446 | 4,568 | Default curation + Gopher heuristic rules (**7.4x vs datatrove**) |
| datatrove 0.11.0 (\`GopherQualityFilter\`) | 8,272.45 | 604 | 110 | In-memory single-process loop using spaCy \`en\` word tokenizer |

### Deduplication (5,000 documents)

| Tool | Time (ms) | Docs/sec | Kept | Removed | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| shardmill-rs 0.2.0 (Rust CLI, exact+MinHash LSH) | 568.87 | 8,789 | 423 | 4,577 | exact=509 + near=4,068; includes JSONL I/O (**1.18x faster than Dolma exact-only**) |
| Dolma 1.2.1 (Rust CLI, exact bloom dedupe) | 673.40 | 7,425 | tagged | exact-only | End-to-end process: \`.jsonl.gz\` read + Rust bloom filter + attribute write |
| shardmill 0.2.0 (Python, exact+MinHash LSH) | 7,259.15 | 689 | 423 | 4,577 | exact=509 + near=4,068 (identical result to Rust) |
