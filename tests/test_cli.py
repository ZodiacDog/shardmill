# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""End-to-end CLI tests for every shardmill (Python) and shardmill-rs (Rust) subcommand."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _tools import shardmill_console_script

from shardmill import __version__
from shardmill.flux_shards import ShardReader

ROOT = Path(__file__).resolve().parents[1]
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"

GOOD = (
    "Deterministic curation scores each document by alphabetic density, vocabulary richness, "
    "repetition, and character entropy before the policy gate decides whether it belongs in the "
    "training corpus. Careful filtering improves downstream model quality."
)
OTHER = (
    "Sequence packing places several documents into one fixed length block while keeping "
    "attention strictly inside each document so nothing leaks across boundaries at all."
)
THIRD = (
    "Binary shards written with the FLUX protocol carry checksums so a corrupted or truncated "
    "file is rejected before any training step can consume its contents downstream."
)


@pytest.fixture(scope="module")
def rust_bin() -> str:
    if not RUST_BIN.is_file():
        cargo = shutil.which("cargo")
        if cargo is None:
            pytest.fail("shardmill-rs missing and cargo unavailable")
        subprocess.run([cargo, "build", "--release"], cwd=ROOT / "rust", check=True, timeout=600)
    return str(RUST_BIN)


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    docs = [GOOD, OTHER, THIRD, GOOD, "short", "$#@! " * 30, OTHER + " Contact me@example.com from 10.1.2.3."]
    docs += [
        f"Document {i} explains how deterministic data pipelines keep experiments reproducible "
        f"across machines, seeds, and shard layouts for topic {i % 5} in run {i}."
        for i in range(40)
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
    return p


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False, cwd=ROOT)


def py(*args: str) -> subprocess.CompletedProcess[str]:
    return run([sys.executable, "-m", "shardmill.cli", *args])


def rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Help / usage
# ---------------------------------------------------------------------------


def test_python_help_lists_all_subcommands() -> None:
    proc = py("--help")
    assert proc.returncode == 0
    for cmd in ("curate", "dedup", "pack", "write-shards", "inspect-shards", "train-plan", "bench"):
        assert cmd in proc.stdout


def test_python_console_script_installed() -> None:
    exe = Path(shardmill_console_script())
    assert exe.is_file()
    assert run([str(exe), "--help"]).returncode == 0


def test_python_requires_subcommand() -> None:
    assert py().returncode != 0
    assert py("no-such-command").returncode != 0


def test_rust_usage_and_version(rust_bin: str) -> None:
    proc = run([rust_bin])
    assert "curate" in proc.stdout + proc.stderr
    ver = run([rust_bin, "--version"])
    assert ver.returncode == 0
    assert __version__ in ver.stdout
    assert run([rust_bin, "no-such-command"]).returncode != 0


# ---------------------------------------------------------------------------
# curate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["python", "rust"])
def test_cli_curate(impl: str, rust_bin: str, corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / f"{impl}_kept.jsonl"
    args = ["curate", str(corpus), "-o", str(out), "--scrub-hygiene"]
    proc = py(*args) if impl == "python" else run([rust_bin, *args])
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    n_docs = len(corpus.read_text(encoding="utf-8").splitlines())
    assert summary["total"] == n_docs
    assert summary["kept"] + summary["dropped"] == summary["total"]
    assert summary["high_signal"] + summary["standard"] == summary["kept"]
    assert summary["redactions"] >= 2
    kept = rows(out)
    assert len(kept) == summary["kept"]
    assert all(set(r) == {"doc_id", "tier", "text"} for r in kept)
    assert all("me@example.com" not in str(r["text"]) for r in kept)


def test_cli_curate_min_chars_python(corpus: Path) -> None:
    low = json.loads(py("curate", str(corpus), "--min-chars", "8").stdout)
    high = json.loads(py("curate", str(corpus), "--min-chars", "100000").stdout)
    assert high["kept"] == 0
    assert low["kept"] >= json.loads(py("curate", str(corpus)).stdout)["kept"]


def test_cli_curate_plain_text_input(tmp_path: Path, rust_bin: str) -> None:
    src = tmp_path / "docs.txt"
    src.write_text(f"{GOOD}\n{OTHER}\ntiny\n" + "\n", encoding="utf-8")
    a = json.loads(py("curate", str(src)).stdout)
    b = json.loads(run([rust_bin, "curate", str(src)]).stdout)
    assert a == b
    assert a["total"] == 3


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["python", "rust"])
def test_cli_dedup(impl: str, rust_bin: str, corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / f"{impl}_dedup.jsonl"
    args = ["dedup", str(corpus), "--output", str(out), "--threshold", "0.8"]
    proc = py(*args) if impl == "python" else run([rust_bin, *args])
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["kept"] + summary["exact_duplicates"] + summary["near_duplicates"] == summary["total"]
    assert summary["exact_duplicates"] >= 1  # GOOD appears twice
    assert len(rows(out)) == summary["kept"]


def test_cli_dedup_options_parity(rust_bin: str, corpus: Path) -> None:
    opts = ["--ngram-size", "2", "--num-perm", "32", "--threshold", "0.6"]
    a = py("dedup", str(corpus), *opts)
    b = run([rust_bin, "dedup", str(corpus), *opts])
    assert a.returncode == 0 and b.returncode == 0
    assert json.loads(a.stdout) == json.loads(b.stdout)


# ---------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["python", "rust"])
@pytest.mark.parametrize("strategy", ["best_fit_decreasing", "greedy_fit"])
def test_cli_pack(impl: str, strategy: str, rust_bin: str, corpus: Path) -> None:
    args = ["pack", str(corpus), "--seq-len", "64", "--strategy", strategy]
    proc = py(*args) if impl == "python" else run([rust_bin, *args])
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["seq_len"] == 64
    assert stats["total_capacity"] == stats["blocks_count"] * 64
    assert stats["padding_tokens"] == stats["total_capacity"] - stats["total_tokens"]
    assert 0 <= stats["utilization_pct"] <= 100


def test_cli_pack_boundary_mode_parity(rust_bin: str, corpus: Path) -> None:
    args = ["pack", str(corpus), "--seq-len", "128", "--boundary-mode"]
    a = json.loads(py(*args).stdout)
    b = json.loads(run([rust_bin, *args]).stdout)
    assert a == b
    assert a["padding_reduction_pct"] == 0.0


def test_cli_pack_invalid_strategy_python(corpus: Path) -> None:
    assert py("pack", str(corpus), "--strategy", "bogus").returncode != 0


# ---------------------------------------------------------------------------
# write-shards / inspect-shards (Python only; Rust crate has no shard writer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [[], ["--no-compress"], ["--hmac-key", "s3cret"], ["--no-compress", "--hmac-key", "k"]])
def test_cli_write_and_inspect_shards(extra: list[str], corpus: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "shards"
    w = py("write-shards", str(corpus), str(out_dir), "--seq-len", "64", "--blocks-per-shard", "2", *extra)
    assert w.returncode == 0, w.stderr
    manifest = json.loads(w.stdout)
    assert manifest["flux_version"] == "2.1.0"
    assert manifest["compressed"] is ("--no-compress" not in extra)
    assert manifest["signed"] is ("--hmac-key" in extra)
    assert (out_dir / "manifest.json").is_file()
    assert len(list(out_dir.glob("shard-*.flx"))) == manifest["total_shards"]

    key_args = extra[extra.index("--hmac-key") :] if "--hmac-key" in extra else []
    i = py("inspect-shards", str(out_dir), *key_args)
    assert i.returncode == 0, i.stderr
    inspected = json.loads(i.stdout)
    assert inspected["verified"] is True
    assert inspected["verified_blocks"] == manifest["total_blocks"]
    for k, v in manifest.items():
        assert inspected[k] == v

    key = key_args[1].encode() if key_args else None
    reader = ShardReader(out_dir, hmac_key=key)
    assert sum(1 for _ in reader.iter_blocks()) == manifest["total_blocks"]


def test_cli_inspect_detects_tampering(corpus: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "shards"
    assert py("write-shards", str(corpus), str(out_dir), "--seq-len", "64").returncode == 0
    shard = min(out_dir.glob("shard-*.flx"))
    raw = bytearray(shard.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    shard.write_bytes(bytes(raw))
    proc = py("inspect-shards", str(out_dir))
    assert proc.returncode != 0


def test_cli_inspect_signed_without_key_fails(corpus: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "signed"
    assert py("write-shards", str(corpus), str(out_dir), "--hmac-key", "abc").returncode == 0
    assert py("inspect-shards", str(out_dir)).returncode != 0


def test_cli_inspect_missing_dir(tmp_path: Path) -> None:
    assert py("inspect-shards", str(tmp_path / "nope")).returncode != 0


# ---------------------------------------------------------------------------
# train-plan
# ---------------------------------------------------------------------------


def test_cli_train_plan() -> None:
    proc = py("train-plan", "--target-tokens", "65536", "--seq-len", "2048", "--micro-batch-size", "4", "--world-size", "2")
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan == {
        "target_tokens_per_step": 65536,
        "seq_len": 2048,
        "micro_batch_size": 4,
        "grad_accum_steps": 4,
        "effective_tokens_per_step": 65536,
        "world_size": 2,
    }


def test_cli_train_plan_requires_target() -> None:
    assert py("train-plan").returncode != 0


def test_cli_train_plan_invalid_values() -> None:
    assert py("train-plan", "--target-tokens", "0").returncode != 0


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["python", "rust"])
def test_cli_bench(impl: str, rust_bin: str) -> None:
    args = ["bench", "--docs", "120", "--seq-len", "128"]
    proc = py(*args) if impl == "python" else run([rust_bin, *args])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["docs"] == 120
    for k in ("curate_ms", "dedup_ms", "pack_ms"):
        assert data[k] >= 0
    assert 0 <= data["utilization_pct"] <= 100
    assert 0 <= data["padding_reduction_pct"] <= 100


def test_cli_bench_deterministic_utilization(rust_bin: str) -> None:
    a = json.loads(py("bench", "--docs", "200").stdout)
    b = json.loads(py("bench", "--docs", "200").stdout)
    r = json.loads(run([rust_bin, "bench", "--docs", "200"]).stdout)
    for k in ("utilization_pct", "naive_utilization_pct", "padding_reduction_pct"):
        assert a[k] == b[k] == r[k]


# ---------------------------------------------------------------------------
# policy-check (Rust)
# ---------------------------------------------------------------------------


def test_rust_policy_check(rust_bin: str) -> None:
    proc = run([rust_bin, "policy-check", "--gate", "curriculum", "2", "1", "0", "1"])
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == [{"gate": "curriculum", "sample_weight": 2, "clip_mode": 1}]
    allg = json.loads(run([rust_bin, "policy-check", "3", "3", "0", "0"]).stdout)
    assert {r["gate"] for r in allg} == {"curation", "pack", "curriculum", "admission_v2"}


# ---------------------------------------------------------------------------
# Full pipeline through the CLIs
# ---------------------------------------------------------------------------


def test_full_pipeline_python_cli(corpus: Path, tmp_path: Path) -> None:
    curated = tmp_path / "curated.jsonl"
    assert py("curate", str(corpus), "-o", str(curated)).returncode == 0
    deduped = tmp_path / "deduped.jsonl"
    assert py("dedup", str(curated), "-o", str(deduped)).returncode == 0
    assert len(rows(deduped)) <= len(rows(curated))
    shards = tmp_path / "shards"
    assert py("write-shards", str(deduped), str(shards), "--seq-len", "64").returncode == 0
    assert json.loads(py("inspect-shards", str(shards)).stdout)["verified"] is True


# ---------------------------------------------------------------------------
# Missing input files: concise stderr error, non-zero exit, no traceback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", ["curate", "dedup", "pack"])
@pytest.mark.parametrize("impl", ["python", "rust"])
def test_cli_missing_input_file(impl: str, cmd: str, rust_bin: str, tmp_path: Path) -> None:
    missing = str(tmp_path / "does_not_exist.jsonl")
    proc = py(cmd, missing) if impl == "python" else run([rust_bin, cmd, missing])
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "does_not_exist.jsonl" in proc.stderr
    assert "No such file or directory" in proc.stderr
    assert proc.stdout.strip() == ""


def test_cli_write_shards_missing_input_file(tmp_path: Path) -> None:
    proc = py("write-shards", str(tmp_path / "missing.jsonl"), str(tmp_path / "out"))
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "missing.jsonl" in proc.stderr
