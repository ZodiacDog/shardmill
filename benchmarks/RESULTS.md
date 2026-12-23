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
