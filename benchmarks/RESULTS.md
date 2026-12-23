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

## v0.2.0 head-to-head benchmark (corrected, Dec 23, 2026)

Measured by `benchmarks/bench_head_to_head.py` on a CPU-only host (8 logical CPUs, 15 GiB RAM, Linux 6.12.115+ x86_64, Python 3.12.16). Raw output: `benchmarks/head_to_head_results.json`.

This replaces the earlier v0.2.0 head-to-head table, which used a small synthetic corpus built from repeated template sentences and compared unequal work in places. Earlier numbers from that synthetic run are withdrawn.

**Corpus:** paragraphs from 31 public-domain Project Gutenberg books, grouped into documents of about 220 words: 5,850 documents (5,000 original, 400 injected exact duplicates, 250 injected near duplicates, 200 boilerplate/noise). Corpus SHA-256 `ce88ad2eceb5871fcbe4ba65e09e25ba2b682c45a5dd1dc17e9c2124f18ad3aa`. `seq_len = 2048`.

**Compared versions:** SeqPacker 0.1.3, datatrove 0.10.1, Dolma 1.0.8, NeMo Curator 1.4.0.

**Timing:** median of repeated runs after one warm-up (packing rows against SeqPacker: median of 9). Leftover Ray processes from earlier NeMo Curator attempts were stopped before the final run. Python stages are timed in process; CLI tools include process start and file I/O, as labeled.

### Sequence packing: shardmill `simple_tokenize`

5,850 sequences, 2,018,598 tokens; length-only rows use 5,852 items after splitting sequences longer than `seq_len`, the same lengths for every length-only packer.

| Tool | Work measured | Median ms | Blocks | Utilization |
| --- | --- | ---: | ---: | ---: |
| shardmill Python, full packed blocks, obfd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 191.486 | 1,026 | 96.07% |
| shardmill Python, full packed blocks, ffd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 357.355 | 1,026 | 96.07% |
| shardmill Python, full packed blocks, bfd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 346.630 | 1,026 | 96.07% |
| shardmill pack_lengths (Rust core via ctypes), obfd | bin assignment from integer lengths only | 1.490 | 1,026 | n/a |
| shardmill pack_lengths (Rust core via ctypes), bfd | bin assignment from integer lengths only | 1.429 | 1,026 | n/a |
| shardmill pack_lengths (Rust core via ctypes), ffd | bin assignment from integer lengths only | 1.333 | 1,026 | n/a |
| shardmill pack_lengths (pure Python), obfd | bin assignment from integer lengths only | 32.307 | 1,026 | n/a |
| shardmill pack_lengths (pure Python), bfd | bin assignment from integer lengths only | 32.328 | 1,026 | n/a |
| shardmill pack_lengths (pure Python), ffd | bin assignment from integer lengths only | 81.006 | 1,026 | n/a |
| shardmill Rust core only (native call), obfd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.528 | 1,026 | n/a |
| shardmill Rust core only (native call), bfd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.502 | 1,026 | n/a |
| shardmill Rust core only (native call), ffd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.494 | 1,026 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), obfd | bin assignment from integer lengths only | 0.841 | 1,026 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), ffd | bin assignment from integer lengths only | 0.691 | 1,026 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), bfd | bin assignment from integer lengths only | 0.815 | 1,026 | n/a |
| shardmill-rs CLI end-to-end, obfd | process start + JSONL read + tokenize + full packed-block stats | 211.965 | 1,026 | 96.07% |
| shardmill-rs CLI end-to-end, ffd | process start + JSONL read + tokenize + full packed-block stats | 212.874 | 1,026 | 96.07% |

### Sequence packing: GPT-2 BPE (with EOS, as the CLI adds it)

5,850 sequences, 2,293,000 tokens; length-only rows use 5,854 items after splitting sequences longer than `seq_len`, the same lengths for every length-only packer.

| Tool | Work measured | Median ms | Blocks | Utilization |
| --- | --- | ---: | ---: | ---: |
| shardmill Python, full packed blocks, obfd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 192.002 | 1,165 | 96.11% |
| shardmill Python, full packed blocks, ffd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 373.311 | 1,165 | 96.11% |
| shardmill Python, full packed blocks, bfd | bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries | 382.877 | 1,165 | 96.11% |
| shardmill pack_lengths (Rust core via ctypes), obfd | bin assignment from integer lengths only | 1.524 | 1,165 | n/a |
| shardmill pack_lengths (Rust core via ctypes), bfd | bin assignment from integer lengths only | 1.472 | 1,165 | n/a |
| shardmill pack_lengths (Rust core via ctypes), ffd | bin assignment from integer lengths only | 1.466 | 1,165 | n/a |
| shardmill pack_lengths (pure Python), obfd | bin assignment from integer lengths only | 31.570 | 1,165 | n/a |
| shardmill pack_lengths (pure Python), bfd | bin assignment from integer lengths only | 31.584 | 1,165 | n/a |
| shardmill pack_lengths (pure Python), ffd | bin assignment from integer lengths only | 93.671 | 1,165 | n/a |
| shardmill Rust core only (native call), obfd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.558 | 1,165 | n/a |
| shardmill Rust core only (native call), bfd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.520 | 1,165 | n/a |
| shardmill Rust core only (native call), ffd | bin assignment from integer lengths; writes one bin id per item, no Python grouping | 0.518 | 1,165 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), obfd | bin assignment from integer lengths only | 0.868 | 1,165 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), ffd | bin assignment from integer lengths only | 0.718 | 1,165 | n/a |
| SeqPacker 0.1.3 (Rust/PyO3), bfd | bin assignment from integer lengths only | 0.877 | 1,165 | n/a |
| shardmill-rs CLI end-to-end, obfd | process start + JSONL read + tokenize + full packed-block stats | 2859.800 | 1,165 | 96.11% |
| shardmill-rs CLI end-to-end, ffd | process start + JSONL read + tokenize + full packed-block stats | 2797.464 | 1,165 | 96.11% |

Length-only bin assignment is the equal-work comparison with SeqPacker. Called from Python, `shardmill.pack_lengths` (Rust core through ctypes) is slower than SeqPacker, mostly because it converts the input and groups the result into Python lists of bins. The native call alone, which writes one bin id per item and does no Python grouping, is faster than SeqPacker's Python call, but it does less output work, so it is not an equal-work win. All length-only rows produced the same block counts.

### Quality filtering

| Tool | Median ms | Docs/sec | Kept |
| --- | ---: | ---: | ---: |
| shardmill Python, default preset | 1,668.60 | 3,505.9 | 5,650 |
| shardmill Python, gopher preset | 2,667.90 | 2,192.7 | 5,626 |
| shardmill-rs CLI end-to-end, default preset | 685.42 | 8,534.9 | 5,650 |
| datatrove 0.10.1 GopherQualityFilter | 19,504.13 | 299.9 | 4,332 |

shardmill's `gopher` preset and datatrove's `GopherQualityFilter` agree on 77.47% of documents. Most of the disagreement is datatrove dropping 1,302 documents as `gopher_below_alpha_threshold`: its spaCy word splitter counts curly quotes and punctuation as separate tokens, which pushes dialogue-heavy literary text under the 80% alphabetic-word rule. shardmill's word regex does not count those marks as words. So the kept counts are not directly comparable; the timings compare each tool's own Gopher-style filtering.

### Deduplication

| Tool | Median ms | Docs/sec | Result |
| --- | ---: | ---: | --- |
| shardmill Python, exact + MinHash LSH near dedup | 27,256.41 | 214.6 | kept 5,024 (592 exact + 234 near) |
| shardmill-rs CLI end-to-end, exact + MinHash LSH near dedup | 877.13 | 6,669.4 | kept 5,024 (592 exact + 234 near) |
| Dolma 1.0.8 CLI, exact document bloom dedupe (tags only) | 5,251.15 | 1,114.0 | tagged 597 exact duplicates |
| datatrove 0.10.1 exact dedup (3 local stages, disk) | 502.38 | 11,644.6 | kept 5,253, removed 597 |

Dolma and datatrove do exact document deduplication only; both removed the same 597 later exact copies. shardmill does exact plus MinHash LSH near deduplication, so it removes more (826) and does more work; its speed is not an equal-work comparison with exact-only tools. Of shardmill's 826 removals, 826 were verified as exact or near duplicates (word-trigram Jaccard >= 0.80) of the kept representative of their cluster, and 0 were not. 629 of 650 injected duplicates ended up in a cluster with their source. shardmill keeps the first document of each cluster, so a removed document labeled `original` can be the source whose injected copy came first; that is why removals are verified against the kept representative rather than by label.

### NeMo Curator on CPU

- NeMo Curator CPU pipeline (Xenna/Ray): JSONL read + WordCountFilter(min_words=50) + JSONL write: median wall time 9,484.47 ms, kept 5,650. This includes process start and Ray startup, and the filter (word count >= 50) is not the same rule as shardmill's default preset, although both kept 5,650.
- Exact dedup: not run: ModuleNotFoundError: No module named 'cudf'. NeMo Curator's deduplication needs RAPIDS cuDF and a GPU, which this host does not have.

These are single-machine measurements on one public-domain corpus. Other corpora, tokenizers, and hardware will give different numbers.
