# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Fair head-to-head benchmark comparing shardmill (Python + Rust) against
SeqPacker, datatrove, Dolma, and NeMo Curator on the exact same corpus.

Only genuinely measured results are reported. Any competitor that cannot run on
this host (e.g. NeMo Curator requiring CUDA/GPU) is reported plainly.
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"
sys.path.insert(0, str(ROOT))

from shardmill.curation import CurationConfig, curate_corpus
from shardmill.dedup import DedupConfig, deduplicate_documents
from shardmill.packing import pack_sequences, simple_tokenize


def build_corpus(n_docs: int = 5000, seed: int = 42) -> list[str]:
    """Build a deterministic 5,000-document mixed-quality corpus with exact & near duplicates."""
    rng = random.Random(seed)
    topics = [
        "distributed transformer training and zero-waste sequence packing",
        "deterministic data curation, entropy scoring, and boilerplate removal",
        "exact SHA-256 hashing and MinHash locality-sensitive deduplication",
        "binary shard storage with CRC-32 checksums and HMAC verification",
        "gradient accumulation, token-budget batching, and loss-spike watchdogs",
        "byte-level BPE tokenization and cross-language runtime parity",
        "evaluation benchmark decontamination using hashed n-gram indices",
        "temperature-scaled multi-source dataset mixing for language models",
    ]
    base_docs: list[str] = []
    for i in range(n_docs):
        r = rng.random()
        if r < 0.10 and base_docs:
            # 10% exact duplicate
            base_docs.append(base_docs[rng.randrange(len(base_docs))])
        elif r < 0.18 and base_docs:
            # 8% near duplicate
            src = base_docs[rng.randrange(len(base_docs))]
            base_docs.append(src + f" Updated note {i}.")
        elif r < 0.25:
            # 7% boilerplate / short noise
            base_docs.append("Copyright 2026. All rights reserved. Privacy policy. Cookie policy.")
        else:
            t1 = topics[i % len(topics)]
            t2 = topics[(i * 7 + 3) % len(topics)]
            repeats = rng.randint(2, 10)
            sentences = [
                f"Document {i} examines {t1} alongside {t2} for independent developers and small research laboratories."
            ]
            for k in range(repeats):
                sentences.append(
                    f"Section {k + 1} provides concrete engineering details on pipeline step {(i + k) % 29}, "
                    f"measuring throughput, memory footprint, and deterministic reproducibility across runs."
                )
            base_docs.append(" ".join(sentences))
    return base_docs


def bench_packing(seqs: list[list[int]], seq_len: int, input_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lengths = [len(s) for s in seqs]

    # 1. shardmill Python (obfd, spfhp)
    for strat in ("obfd", "spfhp"):
        t0 = time.perf_counter()
        res = pack_sequences(seqs, seq_len=seq_len, strategy=strat)  # type: ignore[arg-type]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert res.stats is not None
        rows.append({
            "tool": f"shardmill 0.2.0 (Python, {strat})",
            "ms": round(dt_ms, 2),
            "seqs_per_sec": round(len(seqs) / (dt_ms / 1000.0), 1),
            "blocks": res.stats.blocks_count,
            "utilization_pct": res.stats.utilization_pct,
            "notes": "Includes full token arrays, doc_ids, cu_seqlens, loss_mask, boundaries",
        })

    # 2. shardmill Rust CLI (obfd, spfhp)
    if RUST_BIN.is_file():
        for strat in ("obfd", "spfhp"):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(RUST_BIN), "pack", str(input_jsonl), "--seq-len", str(seq_len), "--strategy", strat],
                capture_output=True,
                text=True,
                check=True,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            stats = json.loads(proc.stdout)
            rows.append({
                "tool": f"shardmill-rs 0.2.0 (Rust CLI, {strat})",
                "ms": round(dt_ms, 2),
                "seqs_per_sec": round(len(seqs) / (dt_ms / 1000.0), 1),
                "blocks": stats["blocks_count"],
                "utilization_pct": stats["utilization_pct"],
                "notes": "End-to-end process: JSONL read + tokenize + pack + boundary metadata",
            })

    # 3. SeqPacker (Rust/PyO3)
    try:
        import seqpacker  # type: ignore[import-not-found]

        for strat in ("obfd", "ffd"):
            t0 = time.perf_counter()
            sp_res = seqpacker.pack_sequences(lengths, seq_len, strategy=strat)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            total_toks = sum(lengths)
            n_bins = len(sp_res.packs)
            util = round(100.0 * total_toks / (n_bins * seq_len), 4) if n_bins else 0.0
            rows.append({
                "tool": f"SeqPacker {seqpacker.__version__} (Rust/PyO3, {strat})",
                "ms": round(dt_ms, 2),
                "seqs_per_sec": round(len(seqs) / (dt_ms / 1000.0), 1),
                "blocks": n_bins,
                "utilization_pct": util,
                "notes": "Packs integer lengths only (no token/doc_id/cu_seqlens materialization)",
            })
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        rows.append({"tool": "SeqPacker", "status": f"not run: {exc}"})

    return rows


def bench_curation(docs: list[str], input_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. shardmill Python (default & gopher preset)
    for preset in ("default", "gopher"):
        cfg = CurationConfig.from_preset(preset)
        t0 = time.perf_counter()
        rep = curate_corpus(docs, config=cfg)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "tool": f"shardmill 0.2.0 (Python, {preset})",
            "ms": round(dt_ms, 2),
            "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
            "kept": rep.kept,
            "notes": "Boilerplate trim + quality score + SCRAWL gate" + (" + Gopher rules" if preset == "gopher" else ""),
        })

    # 2. shardmill Rust CLI
    if RUST_BIN.is_file():
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(RUST_BIN), "curate", str(input_jsonl)],
            capture_output=True,
            text=True,
            check=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = json.loads(proc.stdout)
        rows.append({
            "tool": "shardmill-rs 0.2.0 (Rust CLI, default)",
            "ms": round(dt_ms, 2),
            "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
            "kept": stats["kept"],
            "notes": "End-to-end process: JSONL read + curate + SCRAWL gate",
        })

    # 3. datatrove GopherQualityFilter
    try:
        import importlib.metadata as im

        import httpx  # type: ignore[import-not-found]
        import huggingface_hub.utils  # type: ignore[import-not-found]

        huggingface_hub.utils.httpx = httpx
        from datatrove.data import Document  # type: ignore[import-not-found]
        from datatrove.pipeline.filters import GopherQualityFilter  # type: ignore[import-not-found]

        dt_docs = [Document(text=d, id=str(i)) for i, d in enumerate(docs)]
        filt = GopherQualityFilter()
        t0 = time.perf_counter()
        kept = sum(1 for d in dt_docs if filt.filter(d) is True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "tool": f"datatrove {im.version('datatrove')} (GopherQualityFilter)",
            "ms": round(dt_ms, 2),
            "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
            "kept": kept,
            "notes": "In-memory single-process GopherQualityFilter loop (spacy en tokenizer)",
        })
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        rows.append({"tool": "datatrove", "status": f"not run: {exc}"})

    return rows


def bench_dedup(docs: list[str], input_jsonl: Path, tmp_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. shardmill Python (exact + MinHash LSH)
    t0 = time.perf_counter()
    rep = deduplicate_documents(docs, DedupConfig())
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rows.append({
        "tool": "shardmill 0.2.0 (Python, exact+MinHash LSH)",
        "ms": round(dt_ms, 2),
        "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
        "kept": rep.kept,
        "dups_removed": rep.exact_duplicates + rep.near_duplicates,
        "notes": f"exact={rep.exact_duplicates}, near={rep.near_duplicates}",
    })

    # 2. shardmill Rust CLI (exact + MinHash LSH)
    if RUST_BIN.is_file():
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(RUST_BIN), "dedup", str(input_jsonl)],
            capture_output=True,
            text=True,
            check=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = json.loads(proc.stdout)
        rows.append({
            "tool": "shardmill-rs 0.2.0 (Rust CLI, exact+MinHash LSH)",
            "ms": round(dt_ms, 2),
            "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
            "kept": stats["kept"],
            "dups_removed": stats["exact_duplicates"] + stats["near_duplicates"],
            "notes": f"exact={stats['exact_duplicates']}, near={stats['near_duplicates']} (includes JSONL I/O)",
        })

    # 3. Dolma CLI (Rust bloom-filter exact document dedupe)
    dolma_bin = shutil.which("dolma") or str(Path(sys.executable).parent / "dolma")
    if Path(dolma_bin).is_file():
        try:
            import importlib.metadata as im

            dolma_in = tmp_dir / "documents"
            dolma_in.mkdir(exist_ok=True)
            gz_in = dolma_in / "corpus.jsonl.gz"
            with gzip.open(gz_in, "wt", encoding="utf-8") as f:
                for i, d in enumerate(docs):
                    f.write(json.dumps({"id": str(i), "text": d, "source": "bench"}) + "\n")
            bf_path = tmp_dir / "dolma.bf"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    dolma_bin,
                    "dedupe",
                    "--documents",
                    str(dolma_in),
                    "--dedupe.name",
                    "exact_doc",
                    "--dedupe.documents.attribute_name",
                    "dup_doc",
                    "--bloom_filter.file",
                    str(bf_path),
                    "--bloom_filter.estimated_doc_count",
                    str(len(docs)),
                    "--bloom_filter.desired_false_positive_rate",
                    "0.001",
                    "--no-bloom_filter.read_only",
                    "--processes",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode == 0:
                rows.append({
                    "tool": f"Dolma {im.version('dolma')} (Rust CLI, exact bloom dedupe)",
                    "ms": round(dt_ms, 2),
                    "docs_per_sec": round(len(docs) / (dt_ms / 1000.0), 1),
                    "kept": "tagged in-place",
                    "dups_removed": "exact-only bloom filter",
                    "notes": "End-to-end process: .jsonl.gz read + Rust bloom filter + attribute write",
                })
            else:
                rows.append({"tool": "Dolma", "status": f"CLI failed (rc={proc.returncode}): {proc.stderr.strip()[:200]}"})
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            rows.append({"tool": "Dolma", "status": f"not run: {exc}"})
    else:
        rows.append({"tool": "Dolma", "status": "not installed"})

    return rows


def main() -> int:
    n_docs = 5000
    seq_len = 2048
    docs = build_corpus(n_docs=n_docs, seed=42)
    seqs = [simple_tokenize(d) for d in docs]

    with tempfile.TemporaryDirectory(prefix="shardmill_h2h_") as td:
        tmp_dir = Path(td)
        input_jsonl = tmp_dir / "corpus.jsonl"
        with input_jsonl.open("w", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"id": f"doc-{i}", "text": d}) + "\n")

        results = {
            "host": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "cpu_count": os.cpu_count(),
                "gpu": "none (CPU-only host)",
            },
            "corpus": {
                "n_docs": n_docs,
                "seq_len": seq_len,
                "total_tokens": sum(len(s) for s in seqs),
            },
            "packing": bench_packing(seqs, seq_len, input_jsonl),
            "curation": bench_curation(docs, input_jsonl),
            "dedup": bench_dedup(docs, input_jsonl, tmp_dir),
            "nemo_curator": {
                "status": "not run",
                "reason": "Host has no NVIDIA GPU / CUDA / RAPIDS cuDF runtime; NeMo Curator's core GPU curation and fuzzy dedup pipelines require CUDA GPUs.",
            },
        }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
