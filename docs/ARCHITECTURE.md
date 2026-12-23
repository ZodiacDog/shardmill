# shardmill architecture

Author and lead: Michael L. McKnight (ML), ML Innovations Research Lab.
Contributor: Korg (AI assistant, Grok Bot).

## End-to-end pipeline

```text
 raw documents (.jsonl or one doc per line)
        |
        v
 [1] curation          shardmill/curation.py      rust/src/curation.rs
     score, trim boilerplate, optional email/IP scrub,
     curation_gate (SCRAWL) -> keep/drop + tier
        |
        v
 [2] deduplication     shardmill/dedup.py         rust/src/dedup.rs
     exact SHA-256, then MinHash + LSH near-dup with Jaccard confirmation
        |
        v
 [3] tokenization      shardmill/packing.py simple_tokenize (hash tokenizer)
        |              or token ids from your own tokenizer
        v
 [4] packing           shardmill/packing.py       rust/src/packing.rs
     pack_policy (SCRAWL) -> skip / pack / split / isolate
     best_fit_decreasing or greedy_fit -> PackedBlock list
        |
        v
 [5] FLUX shards       shardmill/flux_shards.py   (Python only)
     shard-NNNNN.flx files + manifest.json
        |
        v
 [6] training loop     shardmill/training.py      (Python only)
     ShardStream, curriculum, token-budget batching, stability watchdog
```

Every stage is deterministic: the same input and settings always produce the
same output, so a dataset can be rebuilt and checked later.

### 1. Curation

`score_document` measures character count, word count, alphabetic ratio,
symbol ratio, unique-word ratio, duplicate-line ratio, duplicate-trigram ratio,
and Shannon entropy, and derives a quality score plus length and quality
buckets. Leading and trailing boilerplate lines (cookie notices, copyright
footers, navigation) are trimmed first. The buckets are passed to
`curation_gate`, which returns a decision (drop or keep) and a tier
(reject, standard, or high signal). With `scrub_hygiene` enabled, email
addresses and IPv4 addresses are replaced with redaction markers.

### 2. Deduplication

Documents are normalized (whitespace collapsed) and hashed with SHA-256 to
remove exact duplicates, keeping the first occurrence. Remaining documents are
turned into word n-gram shingles (default 3) and 64-permutation MinHash
signatures. LSH banding proposes candidate pairs, and candidates are confirmed
with exact Jaccard similarity against the threshold (default 0.80) before a
document is dropped as a near duplicate.

### 3-4. Tokenization and packing

`simple_tokenize` is a deterministic, dependency-free hash tokenizer used for
offline packing and benchmarks; any tokenizer's integer ids can be packed
instead. `pack_policy` classifies each sequence by length relative to
`seq_len`: too short sequences are skipped, long ones are split into
`seq_len` chunks, and boundary mode isolates a document in its own block.
The remaining segments are placed with best-fit decreasing (default) or greedy
first-fit. Each `PackedBlock` carries `tokens`, `doc_ids`,
`cu_seqlens`, `loss_mask`, `attention_boundaries`, and
`real_tokens`. `PackingStats` reports utilization and compares it with
naive one-document-per-block padding.

### 5-6. Shards and training

See "FLUX 2.1.0 shard format" below and [TRAINING_LOOP.md](TRAINING_LOOP.md).

## Three-way Python / Rust / SCRAWL parity

shardmill keeps its policy decisions in three independent implementations:

| Gate | SCRAWL program | Python | Rust | Domain |
| --- | --- | --- | --- | --- |
| Curation | `scrawl/curation_gate.scrawl` | `policy.curation_gate` | `policy::curation_gate` | 64 states |
| Packing | `scrawl/pack_policy.scrawl` | `policy.pack_policy` | `policy::pack_policy` | 48 states |
| Curriculum | `scrawl/curriculum_gate.scrawl` | `policy.curriculum_gate` | `policy::curriculum_gate` | 48 states |

`scrawl/check_scrawl.py` compiles each SCRAWL program with ROSETTA 1.5.0,
checks that its compiled `.syn` frame round-trips, runs every input in the
domain through SCRAWL, and compares the outputs with Python and with Rust (via
the C ABI in `rust/src/ffi.rs` and `shardmill-rs policy-check`). All 160
cases match. Because the domains are small, this is an exhaustive check, not a
sample.

The data stages are checked separately: the Rust modules are 1:1 ports of the
Python modules, and the test suite compares Python and Rust CLI output for
curation, deduplication, and packing on shared inputs.

## FLUX 2.1.0 shard format

`write_flux_shards` groups packed blocks (default 64 per shard) and encodes
each group as a FLUX payload:

```text
payload = {
  "format": "shardmill.flux.v1",
  "shard_index": <int>,
  "seq_len": <int>,
  "compressed": <bool>,
  "blocks": [
    {
      "block_id", "seq_len", "real_tokens",
      "tokens_b":     little-endian u32 tokens        [zlib if compressed],
      "doc_ids_b":    little-endian i32 doc ids       [zlib if compressed],
      "cu_seqlens_b": little-endian u32 cumulative lengths,
      "loss_mask_b":  bit-packed loss mask            [zlib if compressed],
      "boundaries_b": little-endian u32 (start, end) pairs
    }, ...
  ]
}
```

The payload is framed by the vendored FLUX 2.1.0 `flux_protocol` encoder with
a fixed pre-shared shard dictionary (so every shard is an FLX3 frame), which
stores the repeated field names compactly:

```text
unsigned: FLX3 | message_type | flags=0x01 | dictionary id (4) | varint length | payload
               | CRC-32 (4, LE)
signed:   FLX3 | message_type | flags=0x05 | dictionary id (4) | varint length | payload
               | CRC-32 (4, LE) | HMAC-SHA256 tag (32)
```

Each shard is written as `shard-NNNNN.flx`. `manifest.json` records the
shardmill shard version, `flux_version` (2.1.0), `seq_len`, the
compressed and signed flags, totals, and for each shard its file name, block
count, token counts, byte size, and SHA-256.

### Integrity model

`ShardReader` checks, for every shard it reads:

1. The manifest exists and, if the manifest says the shards are signed, that a
   key was supplied.
2. The shard file exists and its SHA-256 matches the manifest entry.
3. The FLUX frame passes CRC-32 verification, and HMAC-SHA256 verification when
   signed.
4. The decoded payload declares `format == "shardmill.flux.v1"`.

Any failure raises `ShardIntegrityError`, and `shardmill inspect-shards`
exits non-zero. SHA-256 and CRC-32 detect accidental corruption and unsigned
modification; they do not prove who wrote a shard. HMAC-SHA256 adds that
guarantee for anyone who holds the shared key. The reader can resume from a
`(start_shard, start_block)` cursor.

## Lab component lineage

| Lab project | Contribution to shardmill |
| --- | --- |
| FLUX | Vendored `flux_protocol` 2.1.0 (Apache-2.0) provides shard framing, CRC-32, and HMAC-SHA256 |
| SCRAWL-v1.1 | SCRAWL 1.5.0 / ROSETTA toolchain for the three policy programs and `.syn` frames |
| CadenceGate | Pattern of deterministic, human-auditable policy gates |
| BUCKSTOP | Deterministic policy gating pattern used in the curriculum gate |
| KEYSTONE13 | Rolling median/MAD drift detection in the stability watchdog; Python/Rust/SCRAWL parity verification |
| BigFoot | Repository layout (Python, pure-std Rust, SCRAWL), vendored FLUX, pinned ROSETTA in CI |
| Code-Cleaner | Verified, lint-clean module discipline across the three languages |
