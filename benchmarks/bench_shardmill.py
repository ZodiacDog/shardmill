# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Reproducible synthetic-corpus benchmark for shardmill (Python vs Rust).

Usage:
  .venv/bin/python benchmarks/bench_shardmill.py [--docs 2400] [--repeats 5] [--json out.json]
                                                 [--markdown benchmarks/RESULTS.md]

The corpus is generated from a fixed seed, so every run sees identical documents:
varied-length prose, exact duplicates, near duplicates, boilerplate, and noise.
Python stages are timed in-process; Rust stages are timed through the
shardmill-rs CLI (process startup + file I/O included) on the same JSONL input.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import shardmill
from shardmill.curation import curate_corpus
from shardmill.dedup import deduplicate_documents
from shardmill.flux_shards import ShardReader, write_flux_shards
from shardmill.packing import pack_sequences, simple_tokenize
from shardmill.training import StabilityConfig, simulate_training_loop

RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"
SEED = 20261222
BT = chr(96)

VOCAB = ["the", "model", "training", "data", "pipeline", "shard", "token", "sequence", "quality", "filter", "document", "corpus", "language", "evaluation", "gradient", "batch", "loss", "learning", "system", "design", "network", "research", "method", "result", "analysis", "process", "structure", "function", "value", "number", "memory", "compute", "storage", "index", "stream", "record", "sample", "feature", "signal", "pattern", "measure", "baseline", "optimize", "reliable", "reproducible", "deterministic", "verify", "integrity", "checksum", "manifest", "policy", "gate", "boundary", "attention", "padding", "block", "pack", "dataset", "epoch", "optimizer", "scheduler", "tokenizer", "vocabulary", "embedding", "layer", "transformer", "parameter", "weight", "update", "convergence", "benchmark", "throughput", "latency", "cache", "compression", "binary", "protocol", "validation", "metadata", "science", "experiment", "observation", "hypothesis", "evidence", "measurement", "precision", "accuracy", "robustness"]

TOPICS = ["agriculture", "weather", "software", "history", "biology", "music", "logistics", "energy"]


def code(s: str) -> str:
    return BT + s + BT


def _paragraph(rng: random.Random, words: int, topic: str) -> str:
    sentences: list[str] = []
    left = words
    first = True
    while left > 0:
        k = min(left, rng.randint(8, 24))
        toks = [rng.choice(VOCAB) for _ in range(k)]
        if first:
            toks[0] = topic
            first = False
        sentences.append(" ".join(toks).capitalize() + ".")
        left -= k
    return " ".join(sentences)


def build_corpus(n_base: int, seed: int = SEED) -> tuple[list[str], dict[str, int]]:
    """Deterministically build a mixed corpus of roughly n_base * 1.17 documents."""
    rng = random.Random(seed)
    docs: list[str] = []
    kinds: list[str] = []
    for i in range(n_base):
        topic = TOPICS[i % len(TOPICS)]
        r = rng.random()
        if r < 0.075:
            junk = rng.choice(["$#@! %%% ^^^", "1234 5678 9012", "aaaa aaaa aaaa aaaa", "||| >>> <<< ==="])
            docs.append(" ".join([junk] * rng.randint(5, 20)))
            kinds.append("noise")
        elif r < 0.125:
            body = _paragraph(rng, rng.randint(10, 40), topic)
            docs.append("Skip to main content\nCookie Policy\nPrivacy Policy\n" + body + "\nAll Rights Reserved")
            kinds.append("boilerplate")
        elif r < 0.145:
            docs.append(rng.choice(["short text", "too small", "tiny doc here"]))
            kinds.append("short")
        else:
            length = int(rng.lognormvariate(4.6, 0.8))
            length = max(20, min(length, 3000))
            docs.append(_paragraph(rng, length, topic))
            kinds.append("normal")
    base = [d for d, k in zip(docs, kinds) if k == "normal"]
    n_dup = n_base // 12
    for _ in range(n_dup):
        docs.append(rng.choice(base))
        kinds.append("exact_duplicate")
    for _ in range(n_dup):
        words = rng.choice(base).split()
        for _ in range(max(1, len(words) // 40)):
            words[rng.randrange(len(words))] = rng.choice(VOCAB)
        docs.append(" ".join(words))
        kinds.append("near_duplicate")
    order = list(range(len(docs)))
    rng.shuffle(order)
    return [docs[i] for i in order], dict(Counter(kinds))


def median_time(fn: Callable[[], Any], repeats: int) -> tuple[float, Any]:
    times: list[float] = []
    result: Any = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def run_rust(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run([str(RUST_BIN), *args], capture_output=True, text=True, check=False, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"shardmill-rs {' '.join(args)} failed: {proc.stderr}")
    return json.loads(proc.stdout)


def ensure_rust() -> str:
    if not RUST_BIN.is_file():
        subprocess.run(["cargo", "build", "--release"], cwd=ROOT / "rust", check=True, timeout=1200)
    return subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False).stdout.strip()


def pct(x: float) -> str:
    return f"{x:.2f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=2400, help="base document count (duplicates are added on top)")
    ap.add_argument("--repeats", type=int, default=5, help="timed repetitions; the median is reported")
    ap.add_argument("--json", type=Path, default=None, help="optional path for raw JSON results")
    ap.add_argument("--markdown", type=Path, default=None, help="optional path to write RESULTS.md")
    args = ap.parse_args()

    rustc = ensure_rust()
    docs, composition = build_corpus(args.docs)
    n_docs = len(docs)
    results: dict[str, Any] = {
        "seed": SEED,
        "documents": n_docs,
        "composition": composition,
        "repeats": args.repeats,
    }

    with tempfile.TemporaryDirectory(prefix="shardmill-bench-") as tmp:
        tmpd = Path(tmp)
        raw_path = tmpd / "corpus.jsonl"
        raw_path.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")

        # ---------------- Curation ----------------
        py_cur_t, cur = median_time(lambda: curate_corpus(docs), args.repeats)
        rs_cur_t, rs_cur = median_time(lambda: run_rust(["curate", str(raw_path)]), args.repeats)
        cur_parity = all(
            rs_cur[k] == getattr(cur, k) for k in ("total", "kept", "dropped", "high_signal", "standard")
        )
        results["curation"] = {
            "total": cur.total,
            "kept": cur.kept,
            "dropped": cur.dropped,
            "drop_reasons": cur.drop_reasons,
            "python_s": py_cur_t,
            "rust_s": rs_cur_t,
            "python_docs_per_s": n_docs / py_cur_t,
            "rust_docs_per_s": n_docs / rs_cur_t,
            "rust_speedup": py_cur_t / rs_cur_t,
            "parity": cur_parity,
        }

        kept = cur.kept_texts()
        curated_path = tmpd / "curated.jsonl"
        curated_path.write_text("\n".join(json.dumps({"text": d}) for d in kept) + "\n", encoding="utf-8")

        # ---------------- Deduplication ----------------
        py_dd_t, dd = median_time(lambda: deduplicate_documents(kept), args.repeats)
        rs_dd_t, rs_dd = median_time(lambda: run_rust(["dedup", str(curated_path)]), args.repeats)
        dd_parity = all(
            rs_dd[k] == getattr(dd, k) for k in ("total", "kept", "exact_duplicates", "near_duplicates")
        )
        results["dedup"] = {
            "total": dd.total,
            "kept": dd.kept,
            "exact_duplicates": dd.exact_duplicates,
            "near_duplicates": dd.near_duplicates,
            "duplicate_reduction_pct": 100.0 * (dd.total - dd.kept) / dd.total,
            "python_s": py_dd_t,
            "rust_s": rs_dd_t,
            "python_docs_per_s": dd.total / py_dd_t,
            "rust_docs_per_s": dd.total / rs_dd_t,
            "rust_speedup": py_dd_t / rs_dd_t,
            "parity": dd_parity,
        }

        deduped = [kept[i] for i in dd.kept_indices]
        deduped_path = tmpd / "deduped.jsonl"
        deduped_path.write_text("\n".join(json.dumps({"text": d}) for d in deduped) + "\n", encoding="utf-8")
        seqs = [simple_tokenize(t) for t in deduped]
        total_tokens = sum(len(s) for s in seqs)

        # ---------------- Packing ----------------
        packing: list[dict[str, Any]] = []
        packed_for_shards = None
        for seq_len in (512, 2048):
            for strategy in ("best_fit_decreasing", "greedy_fit"):
                py_t, res = median_time(
                    lambda sl=seq_len, st=strategy: pack_sequences(seqs, seq_len=sl, strategy=st),
                    args.repeats,
                )
                rs_t, rs_stats = median_time(
                    lambda sl=seq_len, st=strategy: run_rust(
                        ["pack", str(deduped_path), "--seq-len", str(sl), "--strategy", st]
                    ),
                    args.repeats,
                )
                st = res.stats
                assert st is not None
                parity = all(
                    rs_stats[k] == getattr(st, k)
                    for k in ("blocks_count", "total_tokens", "padding_tokens", "utilization_pct")
                )
                packing.append(
                    {
                        "seq_len": seq_len,
                        "strategy": strategy,
                        "blocks": st.blocks_count,
                        "naive_blocks": st.naive_blocks,
                        "total_tokens": st.total_tokens,
                        "padding_tokens": st.padding_tokens,
                        "naive_padding_tokens": st.naive_padding_tokens,
                        "utilization_pct": st.utilization_pct,
                        "naive_utilization_pct": st.naive_utilization_pct,
                        "padding_reduction_pct": st.padding_reduction_pct,
                        "python_s": py_t,
                        "rust_s_cli_incl_tokenize": rs_t,
                        "python_tokens_per_s": st.total_tokens / py_t,
                        "rust_tokens_per_s_cli_incl_tokenize": st.total_tokens / rs_t,
                        "parity": parity,
                    }
                )
                if seq_len == 2048 and strategy == "best_fit_decreasing":
                    packed_for_shards = res
        results["packing"] = packing
        results["packing_input_tokens"] = total_tokens

        # ---------------- FLUX shards ----------------
        assert packed_for_shards is not None
        blocks = packed_for_shards.blocks
        jsonl_bytes = (
            "\n".join(json.dumps(b.to_dict(), separators=(",", ":")) for b in blocks) + "\n"
        ).encode()
        jsonl_gz = gzip.compress(jsonl_bytes, compresslevel=6, mtime=0)
        shard_rows: list[dict[str, Any]] = []
        for compress in (False, True):
            for signed in (False, True):
                out = tmpd / f"shards_c{int(compress)}_s{int(signed)}"
                key = b"shardmill-benchmark-key" if signed else None
                manifest = write_flux_shards(blocks, out, blocks_per_shard=64, compress=compress, hmac_key=key)
                ok, verified = ShardReader(out, hmac_key=key).verify_all()
                size = manifest.total_bytes
                shard_rows.append(
                    {
                        "compressed": compress,
                        "signed": signed,
                        "shards": manifest.total_shards,
                        "bytes": size,
                        "size_vs_jsonl_pct": 100.0 * size / len(jsonl_bytes),
                        "reduction_vs_jsonl_pct": 100.0 * (1 - size / len(jsonl_bytes)),
                        "size_vs_jsonl_gzip_pct": 100.0 * size / len(jsonl_gz),
                        "verified": ok and verified == len(blocks),
                    }
                )
        results["flux_shards"] = {
            "blocks": len(blocks),
            "seq_len": 2048,
            "jsonl_bytes": len(jsonl_bytes),
            "jsonl_gzip_bytes": len(jsonl_gz),
            "jsonl_gzip_reduction_pct": 100.0 * (1 - len(jsonl_gz) / len(jsonl_bytes)),
            "variants": shard_rows,
        }

        # ---------------- Training-loop simulation ----------------
        stats = packed_for_shards.stats
        assert stats is not None
        tel = simulate_training_loop(blocks, naive_blocks_equiv=stats.naive_blocks)
        n_steps = len(blocks)
        spike_steps = {n_steps // 4, n_steps // 2, (3 * n_steps) // 4}

        def loss_fn(idx: int, blk: Any) -> tuple[float, float]:
            base = 3.2 * math.exp(-idx / max(n_steps, 1) * 0.8) + 1.1
            jitter = 0.08 * math.sin(idx * 1.7)
            loss = max(0.2, base + jitter)
            grad = 0.75 + 0.15 * abs(math.cos(idx * 0.9))
            if idx in spike_steps:
                return loss * 6.0, 4.0
            return loss, grad

        spike_tel = simulate_training_loop(
            blocks,
            loss_fn=loss_fn,
            stability_config=StabilityConfig(),
            naive_blocks_equiv=stats.naive_blocks,
        )
        decisions = spike_tel.decisions
        spike_log = []
        for s in sorted(spike_steps):
            d = decisions[s]
            recovered_at = None
            for later in decisions[s + 1 :]:
                if later.lr_scale >= 1.0:
                    recovered_at = later.step
                    break
            spike_log.append(
                {
                    "step": d.step,
                    "reason": d.reason,
                    "skipped": d.should_skip,
                    "lr_scale_after": d.lr_scale,
                    "recovered_to_1_at_step": recovered_at,
                    "steps_to_recover": (recovered_at - d.step) if recovered_at else None,
                }
            )
        results["training"] = {
            "blocks": n_steps,
            "naive_blocks": stats.naive_blocks,
            "steps_total": tel.steps_total,
            "effective_token_utilization_pct": tel.effective_token_utilization_pct,
            "wasted_flop_reduction_pct": tel.wasted_flop_reduction_pct,
            "default_curve_steps_skipped": tel.steps_skipped,
            "default_curve_lr_backoffs": tel.lr_backoffs,
            "spike_run": {
                "injected_spikes": len(spike_steps),
                "steps_skipped": spike_tel.steps_skipped,
                "steps_executed": spike_tel.steps_executed,
                "lr_backoffs": spike_tel.lr_backoffs,
                "spikes": spike_log,
            },
        }

    results["environment"] = {
        "measured_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "rustc": rustc,
        "shardmill": shardmill.__version__,
    }

    text = json.dumps(results, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(render_markdown(results), encoding="utf-8")
    return 0


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def render_markdown(r: dict[str, Any]) -> str:
    env = r["environment"]
    c = r["curation"]
    d = r["dedup"]
    f = r["flux_shards"]
    t = r["training"]
    comp = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sorted(r["composition"].items()))
    lines = [
        "# shardmill benchmark results",
        "",
        f"Measured {env['measured_at']} by {code('benchmarks/bench_shardmill.py')} (shardmill {env['shardmill']}).",
        "",
        "## Environment",
        "",
        f"- CPU: {env['cpu']} ({env['logical_cpus']} logical CPUs)",
        f"- OS: {env['os']}",
        f"- Python: {env['python']}",
        f"- Rust: {env['rustc']}",
        f"- Corpus: {r['documents']} synthetic documents, seed {r['seed']} ({comp})",
        (f"- Timing: median of {r['repeats']} runs. Python stages are timed in-process; Rust stages are timed "
        f"through the {code('shardmill-rs')} CLI, so Rust times include process startup and file I/O."),
        "",
        "## Curation",
        "",
        "| Implementation | Time (s) | Docs/sec |",
        "| --- | ---: | ---: |",
        f"| Python | {c['python_s']:.4f} | {c['python_docs_per_s']:,.0f} |",
        f"| Rust (shardmill-rs) | {c['rust_s']:.4f} | {c['rust_docs_per_s']:,.0f} |",
        "",
        f"Rust speedup: **{c['rust_speedup']:.2f}x**. Kept {c['kept']} of {c['total']} documents "
        f"({c['dropped']} dropped: "
        + ", ".join(f"{k} {v}" for k, v in sorted(c["drop_reasons"].items()))
        + f"). Python/Rust summaries identical: {'yes' if c['parity'] else 'NO'}.",
        "",
        "## Exact + near deduplication",
        "",
        "| Implementation | Time (s) | Docs/sec |",
        "| --- | ---: | ---: |",
        f"| Python | {d['python_s']:.4f} | {d['python_docs_per_s']:,.0f} |",
        f"| Rust (shardmill-rs) | {d['rust_s']:.4f} | {d['rust_docs_per_s']:,.0f} |",
        "",
        (f"Rust speedup: **{d['rust_speedup']:.2f}x**. Input {d['total']} curated documents; kept {d['kept']}; "
        f"removed {d['exact_duplicates']} exact and {d['near_duplicates']} near duplicates "
        f"(**{pct(d['duplicate_reduction_pct'])}** reduction). "
        f"Python/Rust summaries identical: {'yes' if d['parity'] else 'NO'}."),
        "",
        "## Zero-waste packing",
        "",
        (f"Input: {d['kept']} deduplicated documents, {r['packing_input_tokens']:,} tokens "
        f"(Python {code('simple_tokenize')})."),
        "",
        ("| seq_len | Strategy | Blocks | Naive blocks | Utilization | Naive utilization | Padding reduction "
        "| Python tokens/sec | Rust CLI tokens/sec (incl. tokenize + I/O) | Parity |"),
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for p in r["packing"]:
        lines.append(
            f"| {p['seq_len']} | {p['strategy']} | {p['blocks']} | {p['naive_blocks']} | {pct(p['utilization_pct'])} "
            f"| {pct(p['naive_utilization_pct'])} | {pct(p['padding_reduction_pct'])} "
            f"| {p['python_tokens_per_s']:,.0f} | {p['rust_tokens_per_s_cli_incl_tokenize']:,.0f} "
            f"| {'yes' if p['parity'] else 'NO'} |"
        )
    lines += [
        "",
        (f"Naive padding means one document per block, padded to {code('seq_len')}. The Rust CLI also reads and "
        "tokenizes the JSONL input, so its tokens/sec is not directly comparable to in-process Python packing."),
        "",
        "## FLUX 2.1.0 shards vs JSONL",
        "",
        (f"Packed blocks (seq_len {f['seq_len']}): {f['blocks']}. JSONL of the same blocks: "
        f"{f['jsonl_bytes']:,} bytes; gzip -6 JSONL: {f['jsonl_gzip_bytes']:,} bytes "
        f"({pct(f['jsonl_gzip_reduction_pct'])} smaller than JSONL)."),
        "",
        "| FLUX variant | Shards | Bytes | Size vs JSONL | Reduction vs JSONL | Size vs gzip JSONL | Verified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for v in f["variants"]:
        name = ("compressed" if v["compressed"] else "uncompressed") + (", signed" if v["signed"] else ", unsigned")
        lines.append(
            f"| {name} | {v['shards']} | {v['bytes']:,} | {pct(v['size_vs_jsonl_pct'])} "
            f"| {pct(v['reduction_vs_jsonl_pct'])} | {pct(v['size_vs_jsonl_gzip_pct'])} "
            f"| {'yes' if v['verified'] else 'NO'} |"
        )
    s = t["spike_run"]
    lines += [
        "",
        "## Training-loop simulation",
        "",
        f"- Packed blocks: {t['blocks']} vs naive padded blocks: {t['naive_blocks']}.",
        f"- Effective token utilization: {pct(t['effective_token_utilization_pct'])}.",
        ("- Wasted-FLOP reduction vs naive padding (passing "
        f"{code('packing_result.stats.naive_blocks')}): **{pct(t['wasted_flop_reduction_pct'])}**."),
        (f"- Default smooth loss curve: {t['default_curve_steps_skipped']} steps skipped, "
        f"{t['default_curve_lr_backoffs']} LR backoffs."),
        (f"- Spike run: {s['injected_spikes']} injected loss/gradient spikes; {s['steps_skipped']} steps skipped, "
        f"{s['steps_executed']} executed, {s['lr_backoffs']} LR backoffs."),
        "",
        "| Spike step | Reason | Skipped | LR scale after | Recovered to 1.0 at step | Steps to recover |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for sp in s["spikes"]:
        lines.append(
            f"| {sp['step']} | {sp['reason']} | {'yes' if sp['skipped'] else 'no'} | {sp['lr_scale_after']} "
            f"| {sp['recovered_to_1_at_step']} | {sp['steps_to_recover']} |"
        )
    lines += [
        "",
        ("These numbers come from a synthetic corpus on one machine. Real corpora, tokenizers, and hardware "
        "will give different throughput and reduction figures."),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
