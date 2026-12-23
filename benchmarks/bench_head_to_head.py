# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Head-to-head benchmark of shardmill (Python + Rust) against SeqPacker, datatrove,
Dolma, and NeMo Curator on one realistic public-domain corpus.

Corpus: paragraphs from public-domain Project Gutenberg books, grouped into
~220-word documents, plus a controlled injection of exact duplicates (8%),
near duplicates (5%), and boilerplate/noise documents (4%). The injected labels
are kept so deduplication precision and recall can be measured, not just counts.

Fairness rules used here:
- Every timing is the median of repeated runs after one warm-up run.
- Packing is compared on equal work: length-only bin assignment (what SeqPacker
  does) is timed separately from shardmill's full packed-block materialization.
- Quality filtering compares the same Gopher rules in shardmill and datatrove,
  and datatrove results are interpreted correctly (a passing document returns
  True; a failing one returns (False, reason)).
- Only measurements actually run on this host are reported.

Usage:
  python benchmarks/bench_head_to_head.py --books-dir DIR [--json out.json]
DIR must contain Project Gutenberg plain-text files named pg<id>.txt.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata as im
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"
sys.path.insert(0, str(ROOT))

from shardmill.curation import CurationConfig, curate_corpus
from shardmill.dedup import DedupConfig, deduplicate_documents
from shardmill.packing import _native_pack_lib, pack_lengths, pack_sequences, simple_tokenize
from shardmill.tokenizer import BPETokenizer

GPT2_TOKENIZER = os.environ.get("SHARDMILL_GPT2_TOKENIZER", "")


def version_of(dist: str) -> str:
    try:
        return im.version(dist)
    except im.PackageNotFoundError:
        return "not installed"


def median_ms(fn: Callable[[], Any], repeats: int = 5) -> tuple[float, Any]:
    """Warm up once, then return (median milliseconds, last result)."""
    result = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), result


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def gutenberg_documents(path: Path, target_words: int = 220) -> list[str]:
    """Group a Gutenberg book's paragraphs into documents of about target_words words."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    start = txt.find("*** START OF")
    if start != -1:
        start = txt.find("\n", start) + 1
    else:
        start = 0
    end = txt.find("*** END OF")
    body = txt[start : end if end != -1 else len(txt)]
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
    docs: list[str] = []
    buf: list[str] = []
    words = 0
    for p in paragraphs:
        if not p:
            continue
        buf.append(p)
        words += len(p.split())
        if words >= target_words:
            docs.append("\n\n".join(buf))
            buf, words = [], 0
    return docs


def make_near_duplicate(text: str, rng: random.Random) -> str:
    """Create a genuine near duplicate: replace ~3% of words and append a short note."""
    words = text.split(" ")
    n_changes = max(1, len(words) // 33)
    for _ in range(n_changes):
        words[rng.randrange(len(words))] = rng.choice(["very", "quite", "indeed", "perhaps"])
    return " ".join(words) + " " + rng.choice(["Reprinted edition.", "Edited copy.", "Second printing."])


BOILERPLATE = [
    "Copyright 2026. All rights reserved. Privacy policy. Cookie policy. Terms of use. Accept cookies.",
    "Home | About | Contact | Privacy | Terms | Subscribe to our newsletter | Follow us on social media",
    "JavaScript is disabled in your browser. Please enable JavaScript to view this page. Skip to main content.",
]


def build_corpus(books_dir: Path, n_base: int = 5000, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    base: list[str] = []
    books = sorted(books_dir.glob("pg*.txt"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not books:
        raise SystemExit(f"no pg<id>.txt files found in {books_dir}")
    for b in books:
        base.extend(gutenberg_documents(b))
    if len(base) < n_base:
        raise SystemExit(f"only {len(base)} base documents available, need {n_base}")
    chosen = rng.sample(base, n_base)
    records: list[dict[str, Any]] = [{"text": t, "label": "original"} for t in chosen]

    n_exact = round(n_base * 0.08)
    n_near = round(n_base * 0.05)
    n_noise = round(n_base * 0.04)
    for _ in range(n_exact):
        src = chosen[rng.randrange(n_base)]
        records.append({"text": src, "label": "exact_dup"})
    for _ in range(n_near):
        src = chosen[rng.randrange(n_base)]
        records.append({"text": make_near_duplicate(src, rng), "label": "near_dup"})
    for i in range(n_noise):
        records.append({"text": BOILERPLATE[i % len(BOILERPLATE)], "label": "noise"})
    rng.shuffle(records)
    counts: dict[str, int] = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    return {
        "docs": [r["text"] for r in records],
        "labels": [r["label"] for r in records],
        "books": [b.name for b in books],
        "base_available": len(base),
        "counts": counts,
    }


def valid_packing(lengths: list[int], bins: list[list[int]], seq_len: int) -> bool:
    flat = sorted(i for b in bins for i in b)
    return flat == list(range(len(lengths))) and all(sum(lengths[i] for i in b) <= seq_len for b in bins)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def bench_packing(docs: list[str], seq_len: int, tmp: Path, gpt2_path: str) -> dict[str, Any]:
    out: dict[str, Any] = {"tokenizers": {}}
    token_sets: dict[str, list[list[int]]] = {"simple_tokenize": [simple_tokenize(d) for d in docs]}
    if gpt2_path and Path(gpt2_path).is_file():
        gpt2 = BPETokenizer.from_hf_json(gpt2_path)
        token_sets["gpt2_bpe"] = [gpt2.encode(d, add_eos=True) for d in docs]  # CLI pack adds EOS too

    for tok_name, seqs in token_sets.items():
        raw_lengths = [len(s) for s in seqs]
        # SeqPacker rejects sequences longer than the capacity, while shardmill splits them
        # into seq_len chunks. Give every length-only packer the same split lengths, and
        # drop sequences shorter than shardmill's default min_tokens=4.
        lengths: list[int] = []
        for n in raw_lengths:
            if n < 4:
                continue
            if n > seq_len:
                lengths.extend([seq_len] * (n // seq_len))
                if n % seq_len >= 4 or n // seq_len == 0:
                    lengths.append(n % seq_len)
            else:
                lengths.append(n)
        rows: list[dict[str, Any]] = []
        jsonl = tmp / f"pack_{tok_name}.jsonl"
        with jsonl.open("w", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"id": str(i), "text": d}) + "\n")

        for strat in ("obfd", "ffd", "bfd"):
            ms, res = median_ms(lambda s=strat, q=seqs: pack_sequences(q, seq_len=seq_len, strategy=s))  # type: ignore[misc]
            rows.append({
                "tool": f"shardmill Python, full packed blocks, {strat}",
                "work": "bin assignment + tokens, doc_ids, cu_seqlens, loss_mask, boundaries",
                "median_ms": round(ms, 3),
                "bins": res.stats.blocks_count,
                "utilization_pct": res.stats.utilization_pct,
            })

        native = _native_pack_lib()
        backends = (("rust", "python") if native is not None else ("python",))
        for backend in backends:
            for strat in ("obfd", "bfd", "ffd"):
                ms, bins = median_ms(
                    lambda s=strat, bk=backend, q=lengths: pack_lengths(q, seq_len, s, backend=bk), repeats=9
                )
                label = "Rust core via ctypes" if backend == "rust" else "pure Python"
                rows.append({
                    "tool": f"shardmill pack_lengths ({label}), {strat}",
                    "work": "bin assignment from integer lengths only",
                    "median_ms": round(ms, 3),
                    "bins": len(bins),
                    "valid": valid_packing(lengths, bins, seq_len),
                })

        if native:
            # Native-only timing: the Rust core assigns a bin id to every item.
            # Excludes Python-side input conversion and grouping into lists of bins.
            import array
            import ctypes

            src = array.array("I", lengths)
            bin_ids = array.array("I", bytes(4 * len(lengths)))
            u32p = ctypes.POINTER(ctypes.c_uint32)
            p_in = ctypes.cast(src.buffer_info()[0], u32p)
            p_out = ctypes.cast(bin_ids.buffer_info()[0], u32p)
            count = ctypes.c_size_t(0)
            for strat, code in (("obfd", 0), ("bfd", 1), ("ffd", 2)):
                ms, _ = median_ms(
                    lambda c=code, lib=native, a=p_in, b=p_out, q=lengths, n=count: lib.shardmill_pack_lengths(
                        a, len(q), seq_len, c, b, ctypes.byref(n)
                    ),
                    repeats=9,
                )
                rows.append({
                    "tool": f"shardmill Rust core only (native call), {strat}",
                    "work": "bin assignment from integer lengths; writes one bin id per item, no Python grouping",
                    "median_ms": round(ms, 3),
                    "bins": count.value,
                })

        try:
            import seqpacker  # type: ignore[import-not-found]

            for strat in ("obfd", "ffd", "bfd"):
                # Warm-up matters: the first SeqPacker call in a process pays one-time setup.
                ms, sp = median_ms(lambda s=strat, q=lengths: seqpacker.pack_sequences(q, seq_len, strategy=s), repeats=9)
                internal = statistics.median(
                    seqpacker.pack_sequences(lengths, seq_len, strategy=strat).time_ms for _ in range(9)
                )
                rows.append({
                    "tool": f"SeqPacker {version_of('seqpacker')} (Rust/PyO3), {strat}",
                    "work": "bin assignment from integer lengths only",
                    "median_ms": round(ms, 3),
                    "seqpacker_internal_time_ms": round(internal, 3),
                    "bins": len(sp.packs),
                })
        except ImportError as exc:
            rows.append({"tool": "SeqPacker", "status": f"not run: {exc}"})

        if RUST_BIN.is_file():
            tok_args = ["--tokenizer", gpt2_path] if tok_name == "gpt2_bpe" else []
            for strat in ("obfd", "ffd"):
                ms, proc = median_ms(
                    lambda s=strat, j=jsonl, ta=tok_args: subprocess.run(
                        [str(RUST_BIN), "pack", str(j), "--seq-len", str(seq_len), "--strategy", s, *ta],
                        capture_output=True, text=True, check=True, timeout=600,
                    )
                )
                stats = json.loads(proc.stdout)
                rows.append({
                    "tool": f"shardmill-rs CLI end-to-end, {strat}",
                    "work": "process start + JSONL read + tokenize + full packed-block stats",
                    "median_ms": round(ms, 3),
                    "bins": stats["blocks_count"],
                    "utilization_pct": stats["utilization_pct"],
                })

        out["tokenizers"][tok_name] = {
            "sequences": len(seqs),
            "tokens": sum(lengths),
            "min_len": min(lengths),
            "median_len": statistics.median(lengths),
            "max_len": max(lengths),
            "longer_than_seq_len": sum(1 for n in raw_lengths if n > seq_len),
            "length_only_items_after_split": len(lengths),
            "rows": rows,
        }
    return out


def _kept_by_datatrove(result: Any) -> bool:
    return result is True or (isinstance(result, tuple) and result[0] is True)


def bench_curation(docs: list[str], tmp: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jsonl = tmp / "curate.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i, d in enumerate(docs):
            f.write(json.dumps({"id": str(i), "text": d}) + "\n")

    gopher_keep_shardmill: list[bool] | None = None
    for preset in ("default", "gopher"):
        cfg = CurationConfig.from_preset(preset)
        ms, rep = median_ms(lambda c=cfg: curate_corpus(docs, config=c))
        rows.append({
            "tool": f"shardmill Python, {preset} preset",
            "median_ms": round(ms, 2),
            "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
            "kept": rep.kept,
        })
        if preset == "gopher":
            gopher_keep_shardmill = [r.kept for r in rep.records]

    if RUST_BIN.is_file():
        ms, proc = median_ms(lambda: subprocess.run(
            [str(RUST_BIN), "curate", str(jsonl)], capture_output=True, text=True, check=True, timeout=600
        ))
        rows.append({
            "tool": "shardmill-rs CLI end-to-end, default preset",
            "median_ms": round(ms, 2),
            "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
            "kept": json.loads(proc.stdout)["kept"],
        })

    try:
        from datatrove.data import Document  # type: ignore[import-not-found]
        from datatrove.pipeline.filters import GopherQualityFilter  # type: ignore[import-not-found]

        filt = GopherQualityFilter()
        dt_docs = [Document(text=d, id=str(i)) for i, d in enumerate(docs)]
        ms, results = median_ms(lambda: [filt.filter(d) for d in dt_docs])
        dt_keep = [_kept_by_datatrove(r) for r in results]
        reasons: dict[str, int] = {}
        for r in results:
            if isinstance(r, tuple):
                reasons[r[1]] = reasons.get(r[1], 0) + 1
        row: dict[str, Any] = {
            "tool": f"datatrove {version_of('datatrove')} GopherQualityFilter",
            "median_ms": round(ms, 2),
            "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
            "kept": sum(dt_keep),
            "drop_reasons": dict(sorted(reasons.items())),
        }
        if gopher_keep_shardmill is not None:
            row["agreement_with_shardmill_gopher"] = round(
                sum(a == b for a, b in zip(gopher_keep_shardmill, dt_keep, strict=True)) / len(docs), 4
            )
        rows.append(row)
    except ImportError as exc:
        rows.append({"tool": "datatrove", "status": f"not run: {exc}"})
    return rows


def _pair_kind(a: str, b: str, cfg: DedupConfig) -> str | None:
    """Classify a removed document against the document shardmill kept in its cluster."""
    if a == b:
        return "exact"
    from shardmill.dedup import exact_jaccard, word_shingles

    sim = exact_jaccard(word_shingles(a, cfg.ngram_size), word_shingles(b, cfg.ngram_size))
    return "near" if sim >= cfg.jaccard_threshold else None


def _dedup_quality(docs: list[str], labels: list[str], rep: Any) -> dict[str, Any]:
    """Check every removal against its cluster representative and measure injected-duplicate recall.

    Deduplication keeps the first document of each duplicate cluster, which can be the
    injected copy, so a removed *original* is not automatically a false positive. A removal
    counts as correct when the removed document is an exact or near duplicate (word-trigram
    Jaccard >= threshold) of the kept representative of its cluster.
    """
    cfg = DedupConfig()
    kept = set(rep.kept_indices)
    removed_by_label: dict[str, int] = {}
    verified = 0
    unverified: list[int] = []
    injected_total = sum(1 for lab in labels if lab in ("exact_dup", "near_dup"))
    injected_resolved = 0
    for members in rep.clusters.values():
        kept_members = [m for m in members if m in kept]
        representative = kept_members[0] if kept_members else members[0]
        removed_members = [m for m in members if m not in kept]
        if removed_members and any(labels[m] in ("exact_dup", "near_dup") for m in members):
            injected_resolved += sum(1 for m in members if labels[m] in ("exact_dup", "near_dup"))
        for m in removed_members:
            removed_by_label[labels[m]] = removed_by_label.get(labels[m], 0) + 1
            if _pair_kind(docs[m], docs[representative], cfg) is not None:
                verified += 1
            else:
                unverified.append(m)
    removed_total = len(docs) - len(kept)
    return {
        "removed_total": removed_total,
        "removed_by_label": dict(sorted(removed_by_label.items())),
        "removed_verified_duplicate_of_kept_representative": verified,
        "removed_not_verified": len(unverified),
        "injected_duplicates": injected_total,
        "injected_duplicates_resolved": injected_resolved,
    }


def _count_lines(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return sum(1 for _ in f)


def bench_dedup(docs: list[str], labels: list[str], tmp: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jsonl = tmp / "dedup.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i, d in enumerate(docs):
            f.write(json.dumps({"id": str(i), "text": d}) + "\n")

    ms, rep = median_ms(lambda: deduplicate_documents(docs, DedupConfig()), repeats=3)
    rows.append({
        "tool": "shardmill Python, exact + MinHash LSH near dedup",
        "median_ms": round(ms, 2),
        "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
        "kept": rep.kept,
        "exact_duplicates": rep.exact_duplicates,
        "near_duplicates": rep.near_duplicates,
        **_dedup_quality(docs, labels, rep),
    })

    if RUST_BIN.is_file():
        out_path = tmp / "dedup_rs.jsonl"
        ms, proc = median_ms(lambda: subprocess.run(
            [str(RUST_BIN), "dedup", str(jsonl), "-o", str(out_path)],
            capture_output=True, text=True, check=True, timeout=600,
        ), repeats=3)
        stats = json.loads(proc.stdout)
        rows.append({
            "tool": "shardmill-rs CLI end-to-end, exact + MinHash LSH near dedup",
            "median_ms": round(ms, 2),
            "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
            "kept": stats["kept"],
            "exact_duplicates": stats["exact_duplicates"],
            "near_duplicates": stats["near_duplicates"],
        })

    dolma_bin = shutil.which("dolma") or str(Path(sys.executable).parent / "dolma")
    if Path(dolma_bin).is_file():
        dolma_in = tmp / "documents"  # Dolma maps a .../documents/ directory to .../attributes/
        dolma_in.mkdir(exist_ok=True)
        with gzip.open(dolma_in / "corpus.jsonl.gz", "wt", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"id": str(i), "text": d, "source": "bench"}) + "\n")

        bloom_path = tmp / "dolma.bf"
        attr_file = dolma_in.parent / "attributes" / "exact_doc" / "corpus.jsonl.gz"

        def run_dolma() -> subprocess.CompletedProcess[str]:
            # Dolma dedupe is stateful: a bloom filter left from an earlier run marks every
            # document as a duplicate, so reset it (and the attribute output) before each run.
            bloom_path.unlink(missing_ok=True)
            attr_file.unlink(missing_ok=True)
            return subprocess.run(
                [
                    dolma_bin, "dedupe",
                    "--documents", str(dolma_in / "*.gz"),
                    "--dedupe.documents.key", "$.text",
                    "--dedupe.name", "exact_doc",
                    "--dedupe.documents.attribute_name", "dup_doc",
                    "--bloom_filter.file", str(bloom_path),
                    "--bloom_filter.estimated_doc_count", str(len(docs)),
                    "--bloom_filter.desired_false_positive_rate", "0.001",
                    "--no-bloom_filter.read_only",
                    "--processes", "1",
                ],
                capture_output=True, text=True, timeout=600, check=False,
            )

        ms, proc = median_ms(run_dolma, repeats=3)
        attr_file = dolma_in.parent / "attributes" / "exact_doc" / "corpus.jsonl.gz"
        if proc.returncode == 0 and "panicked" not in proc.stderr and attr_file.is_file():
            tagged = 0

            by_id: dict[str, int] = {}
            with gzip.open(attr_file, "rt", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if obj.get("attributes", {}).get("dup_doc"):
                        tagged += 1
                        idx = int(obj["id"])
                        by_id[labels[idx]] = by_id.get(labels[idx], 0) + 1

            idx = len(docs)
            rows.append({
                "tool": f"Dolma {version_of('dolma')} CLI, exact document bloom dedupe (tags only)",
                "median_ms": round(ms, 2),
                "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
                "tagged_duplicates": tagged,
                "tagged_by_label": dict(sorted(by_id.items())),
                "documents_with_attributes": _count_lines(attr_file),
            })
        else:
            tail = [ln for ln in proc.stderr.strip().splitlines() if "panic" in ln or "ERROR" in ln]
            rows.append({"tool": "Dolma", "status": f"CLI failed (rc={proc.returncode}): {' | '.join(tail)[:300]}"})
    else:
        rows.append({"tool": "Dolma", "status": "not installed"})

    # datatrove exact document deduplication: three local stages on disk
    # (signatures, duplicate finding, filtering + write), timed end to end.
    try:
        import glob

        from datatrove.executor.local import LocalPipelineExecutor  # type: ignore[import-not-found]
        from datatrove.pipeline.dedup import exact_dedup  # type: ignore[import-not-found]
        from datatrove.pipeline.readers import JsonlReader  # type: ignore[import-not-found]
        from datatrove.pipeline.writers import JsonlWriter  # type: ignore[import-not-found]

        dt_in = tmp / "dt_in"
        dt_in.mkdir(exist_ok=True)
        shutil.copy(jsonl, dt_in / "corpus.jsonl")
        cfg = exact_dedup.ExactDedupConfig(content_getter=lambda d: d.text.encode("utf-8"))

        def run_dt_exact() -> int:
            base = tmp / "dt_exact"
            shutil.rmtree(base, ignore_errors=True)
            quiet = {"logging_dir": None}
            LocalPipelineExecutor(
                pipeline=[JsonlReader(str(dt_in)), exact_dedup.ExactDedupSignature(output_folder=str(base / "sigs"), config=cfg)],
                tasks=1, workers=1, **quiet,
            ).run()
            LocalPipelineExecutor(
                pipeline=[exact_dedup.ExactFindDedups(data_folder=str(base / "sigs"), output_folder=str(base / "dups"), config=cfg)],
                tasks=1, workers=1, **quiet,
            ).run()
            LocalPipelineExecutor(
                pipeline=[
                    JsonlReader(str(dt_in)),
                    exact_dedup.ExactDedupFilter(data_folder=str(base / "dups"), config=cfg),
                    JsonlWriter(str(base / "out"), compression=None),
                ],
                tasks=1, workers=1, **quiet,
            ).run()
            kept_ids = set()
            for f in glob.glob(str(base / "out" / "*.jsonl")):
                with open(f, encoding="utf-8") as fh:
                    kept_ids.update(int(json.loads(line)["id"]) for line in fh)
            return len(kept_ids)

        ms, kept = median_ms(run_dt_exact, repeats=3)
        rows.append({
            "tool": f"datatrove {version_of('datatrove')} exact dedup (3 local stages, disk)",
            "median_ms": round(ms, 2),
            "docs_per_sec": round(len(docs) / (ms / 1000.0), 1),
            "kept": kept,
            "removed": len(docs) - kept,
        })
    except ImportError as exc:
        rows.append({"tool": "datatrove exact dedup", "status": f"not run: {exc}"})
    return rows


def bench_nemo(tmp: Path) -> dict[str, Any]:
    """Run NeMo Curator's CPU text-filter pipeline; report GPU-only dedup status."""
    result: dict[str, Any] = {"version": version_of("nemo-curator")}
    try:
        import nemo_curator  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        result["cpu_filtering"] = f"not run: {exc}"
        return result
    runner = tmp / "nemo_runner.py"
    in_dir = tmp / "nemo_in"
    in_dir.mkdir(exist_ok=True)
    shutil.copy(tmp / "curate.jsonl", in_dir / "corpus.jsonl")
    out_dir = tmp / "nemo_out"
    runner.write_text(
        "import sys, time, json, glob\n"
        "from nemo_curator.pipeline import Pipeline\n"
        "from nemo_curator.stages.text.io.reader.jsonl import JsonlReader\n"
        "from nemo_curator.stages.text.io.writer.jsonl import JsonlWriter\n"
        "from nemo_curator.stages.text.filters.score_filter import ScoreFilter\n"
        "from nemo_curator.stages.text.filters.heuristic.string import WordCountFilter\n"
        "from nemo_curator.backends.xenna import XennaExecutor\n"
        "p = Pipeline(name='cpu', stages=[JsonlReader(sys.argv[1]), "
        "ScoreFilter(filter_obj=WordCountFilter(min_words=50), text_field='text'), JsonlWriter(sys.argv[2])])\n"
        "t = time.perf_counter()\n"
        "p.run(XennaExecutor())\n"
        "ms = (time.perf_counter() - t) * 1000.0\n"
        "kept = sum(1 for f in glob.glob(sys.argv[2] + '/*.jsonl') for _ in open(f))\n"
        "print(json.dumps({'pipeline_ms': ms, 'kept': kept}))\n",
        encoding="utf-8",
    )
    times = []
    kept = None
    for _ in range(3):
        shutil.rmtree(out_dir, ignore_errors=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(runner), str(in_dir), str(out_dir)],
            capture_output=True, text=True, timeout=900, check=False,
        )
        times.append((time.perf_counter() - t0) * 1000.0)
        if proc.returncode != 0:
            result["cpu_filtering"] = f"failed (rc={proc.returncode}): {proc.stderr.strip()[-300:]}"
            break
        kept = json.loads(proc.stdout.strip().splitlines()[-1])["kept"]
    else:
        result["cpu_filtering"] = {
            "tool": "NeMo Curator CPU pipeline (Xenna/Ray): JSONL read + WordCountFilter(min_words=50) + JSONL write",
            "median_wall_ms_including_process_start_and_ray_startup": round(statistics.median(times), 2),
            "kept": kept,
        }
    dedup = subprocess.run(
        [sys.executable, "-c", "import nemo_curator.stages.deduplication.exact.workflow"],
        capture_output=True, text=True, timeout=300, check=False,
    )
    if dedup.returncode != 0:
        tail = [ln for ln in dedup.stderr.strip().splitlines() if ln.strip()]
        result["exact_dedup"] = f"not run: {tail[-1] if tail else 'failed'}"
    else:
        result["exact_dedup"] = "import succeeded; not benchmarked"
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--books-dir", required=True, type=Path)
    ap.add_argument("--base-docs", type=int, default=5000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpt2-tokenizer", default=GPT2_TOKENIZER)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    corpus = build_corpus(args.books_dir, n_base=args.base_docs, seed=args.seed)
    docs, labels = corpus["docs"], corpus["labels"]
    with tempfile.TemporaryDirectory(prefix="shardmill_h2h_") as td:
        tmp = Path(td)
        (tmp / "curate.jsonl").write_text(
            "".join(json.dumps({"id": str(i), "text": d}) + "\n" for i, d in enumerate(docs)), encoding="utf-8"
        )
        results = {
            "host": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "cpu_count": os.cpu_count(),
                "gpu": "none (CPU-only host)",
            },
            "versions": {d: version_of(d) for d in ("seqpacker", "datatrove", "dolma", "nemo-curator", "spacy")},
            "corpus": {
                "source": "Project Gutenberg public-domain books: " + ", ".join(corpus["books"]),
                "documents": len(docs),
                "label_counts": corpus["counts"],
                "sha256": hashlib.sha256("\n".join(docs).encode("utf-8")).hexdigest(),
                "seq_len": args.seq_len,
            },
            "packing": bench_packing(docs, args.seq_len, tmp, args.gpt2_tokenizer),
            "curation": bench_curation(docs, tmp),
            "dedup": bench_dedup(docs, labels, tmp),
            "nemo_curator": bench_nemo(tmp),
        }
    text = json.dumps(results, indent=2)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
