# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Exact SHA-256 + MinHash/LSH near-duplicate removal: determinism, cluster accounting,
threshold behavior, and Python vs Rust (shardmill-rs dedup) parity."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest
from _tools import shardmill_console_script

from shardmill.dedup import (
    DedupConfig,
    deduplicate_documents,
    exact_hash,
    exact_jaccard,
    minhash_signature,
    normalize_text,
    signature_jaccard,
    word_shingles,
)

ROOT = Path(__file__).resolve().parents[1]
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"

BASE = (
    "The research lab published a deterministic pipeline for curating training data, removing "
    "duplicate documents, packing sequences into fixed length blocks, and writing integrity "
    "checked binary shards for large language model training runs across many machines."
)


@pytest.fixture(scope="module")
def rust_bin() -> str:
    if not RUST_BIN.is_file():
        cargo = shutil.which("cargo")
        if cargo is None:
            pytest.fail("shardmill-rs missing and cargo unavailable")
        subprocess.run([cargo, "build", "--release"], cwd=ROOT / "rust", check=True, timeout=600)
    return str(RUST_BIN)


# ---------------------------------------------------------------------------
# Normalization and exact hashing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Hello   WORLD \n", "hello world"),
        ("a\tb\r\nc", "a b c"),
        ("", ""),
        ("   ", ""),
        ("MiXeD", "mixed"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


def test_exact_hash_is_sha256_of_normalized_text() -> None:
    text = "  The  QUICK brown\nfox "
    assert exact_hash(text) == hashlib.sha256(b"the quick brown fox").hexdigest()
    assert len(exact_hash(text)) == 64


def test_exact_hash_known_vector() -> None:
    assert exact_hash("abc") == hashlib.sha256(b"abc").hexdigest()
    assert exact_hash("") == hashlib.sha256(b"").hexdigest()


def test_exact_duplicates_ignore_case_and_whitespace() -> None:
    docs = [BASE, "  " + BASE.upper() + "  ", BASE.replace(" ", "   "), BASE.replace(" ", "\n")]
    rep = deduplicate_documents(docs)
    assert rep.total == 4
    assert rep.kept == 1
    assert rep.exact_duplicates == 3
    assert rep.near_duplicates == 0
    assert rep.kept_indices == [0]
    assert rep.dropped_indices == [1, 2, 3]
    assert rep.clusters == {0: [0, 1, 2, 3]}
    assert rep.duplicate_rate == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# Shingles, MinHash, Jaccard
# ---------------------------------------------------------------------------


def test_word_shingles_counts() -> None:
    sh = word_shingles("one two three four five", 3)
    assert len(sh) == 3
    assert all(0 <= s < (1 << 64) for s in sh)


def test_word_shingles_short_text_falls_back_to_char_ngrams() -> None:
    sh = word_shingles("hello", 3)
    assert len(sh) == 3  # "hel", "ell", "llo"
    assert word_shingles("", 3) == set()
    assert word_shingles("   ", 3) == set()


def test_minhash_signature_deterministic_and_sized() -> None:
    sh = word_shingles(BASE)
    a = minhash_signature(sh, num_perm=64)
    b = minhash_signature(sh, num_perm=64)
    assert a == b
    assert len(a) == 64
    assert len(minhash_signature(sh, num_perm=128)) == 128
    assert minhash_signature(sh, seed=1) != minhash_signature(sh, seed=2)


def test_minhash_empty_shingles_signature() -> None:
    sig = minhash_signature(set(), num_perm=16)
    assert sig == tuple((1 << 61) - 1 for _ in range(16))


def test_exact_jaccard() -> None:
    assert exact_jaccard(set(), set()) == 1.0
    assert exact_jaccard({1, 2}, set()) == 0.0
    assert exact_jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)
    assert exact_jaccard({1}, {1}) == 1.0


def test_signature_jaccard_estimates_exact_jaccard() -> None:
    words = BASE.split()
    variant = " ".join(words[:-3] + ["different", "closing", "phrase"])
    a, b = word_shingles(BASE), word_shingles(variant)
    exact = exact_jaccard(a, b)
    est = signature_jaccard(minhash_signature(a, num_perm=256), minhash_signature(b, num_perm=256))
    assert abs(exact - est) < 0.1
    same = signature_jaccard(minhash_signature(a), minhash_signature(a))
    assert same == 1.0


def test_signature_jaccard_mismatched_lengths() -> None:
    assert signature_jaccard((1, 2), (1,)) == 0.0
    assert signature_jaccard((), ()) == 0.0


# ---------------------------------------------------------------------------
# Near-duplicate behavior
# ---------------------------------------------------------------------------


def _near_variant(text: str) -> str:
    words = text.split()
    words[-1] = "clusters."
    return " ".join(words)


def test_near_duplicate_detected_at_default_threshold() -> None:
    variant = _near_variant(BASE)
    sim = exact_jaccard(word_shingles(BASE), word_shingles(variant))
    assert sim >= 0.80
    rep = deduplicate_documents([BASE, variant])
    assert rep.kept == 1
    assert rep.near_duplicates == 1
    assert rep.exact_duplicates == 0
    assert rep.clusters == {0: [0, 1]}


def test_distinct_documents_all_kept() -> None:
    docs = [
        BASE,
        "Gardening in winter requires planning soil amendments, mulching beds, and protecting tender roots from frost.",
        "The compiler translates source programs into machine instructions while checking types and reporting errors.",
        "Ocean currents redistribute heat around the planet and strongly influence regional climate patterns.",
    ]
    rep = deduplicate_documents(docs)
    assert rep.kept == 4
    assert rep.exact_duplicates == 0
    assert rep.near_duplicates == 0
    assert rep.kept_indices == [0, 1, 2, 3]
    assert rep.dropped_indices == []
    assert rep.duplicate_rate == 0.0


def test_threshold_behavior_monotonic() -> None:
    words = BASE.split()
    # Replace an increasing fraction of words to create graded similarity.
    variants = []
    for k in (1, 4, 8, 14):
        v = list(words)
        for i in range(k):
            v[-(i + 1)] = f"replacement{i}"
        variants.append(" ".join(v))
    docs = [BASE, *variants]
    kept_counts = []
    for thr in (0.3, 0.5, 0.7, 0.8, 0.9, 0.99):
        rep = deduplicate_documents(docs, DedupConfig(jaccard_threshold=thr))
        kept_counts.append(rep.kept)
    assert kept_counts == sorted(kept_counts), kept_counts
    assert kept_counts[0] <= kept_counts[-1]
    strict = deduplicate_documents(docs, DedupConfig(jaccard_threshold=1.0))
    assert strict.kept == len(docs)


def test_signature_verification_mode_runs() -> None:
    variant = _near_variant(BASE)
    rep = deduplicate_documents([BASE, variant, BASE], DedupConfig(verify_exact_jaccard=False))
    assert rep.exact_duplicates == 1
    assert rep.near_duplicates == 1
    assert rep.kept == 1


def test_explicit_bands_and_invalid_bands() -> None:
    rep = deduplicate_documents([BASE, _near_variant(BASE)], DedupConfig(bands=16))
    assert rep.kept == 1
    with pytest.raises(ValueError, match="divisible"):
        deduplicate_documents([BASE], DedupConfig(num_perm=64, bands=7))


def test_cluster_accounting_mixed() -> None:
    variant = _near_variant(BASE)
    other = "A completely unrelated paragraph about bread baking, sourdough starters, hydration ratios, and oven steam."
    docs = [BASE, other, BASE.upper(), variant, other + " ", "Third unique document describing telescope mirrors and optics design choices."]
    rep = deduplicate_documents(docs)
    assert rep.total == 6
    assert rep.kept + rep.exact_duplicates + rep.near_duplicates == rep.total
    assert sorted(rep.kept_indices + rep.dropped_indices) == list(range(6))
    members = sorted(i for group in rep.clusters.values() for i in group)
    assert members == list(range(6))
    for rep_idx, group in rep.clusters.items():
        assert group[0] == rep_idx
        assert rep_idx in rep.kept_indices
    assert rep.clusters[0][0] == 0
    assert 2 in rep.clusters[0] and 3 in rep.clusters[0]
    assert 4 in rep.clusters[1]


def test_keeps_first_representative() -> None:
    docs = ["zz " + BASE, BASE, BASE]
    rep = deduplicate_documents(docs)
    assert rep.kept_indices[0] == 0


def test_empty_input() -> None:
    rep = deduplicate_documents([])
    assert rep.total == 0
    assert rep.kept == 0
    assert rep.duplicate_rate == 0.0


def test_empty_strings() -> None:
    rep = deduplicate_documents(["", "   ", "\n"])
    assert rep.kept == 1
    assert rep.exact_duplicates == 2


def _corpus(n: int = 250, seed: int = 11) -> list[str]:
    rng = random.Random(seed)
    vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega", "data", "shard", "pack", "train", "model", "loss", "token", "block"]
    docs = [" ".join(rng.choice(vocab) for _ in range(rng.randint(8, 80))) for _ in range(n)]
    for i in range(0, n, 7):
        docs.append(docs[i])
    for i in range(0, n, 9):
        docs.append(docs[i].upper() + "  ")
    for i in range(0, n, 11):
        w = docs[i].split()
        w[-1] = "changed"
        docs.append(" ".join(w))
    docs += ["", "short one", BASE, _near_variant(BASE)]
    return docs


def test_determinism_across_runs_and_seeds() -> None:
    docs = _corpus()
    a = deduplicate_documents(docs)
    b = deduplicate_documents(list(docs))
    assert a == b
    c = deduplicate_documents(docs, DedupConfig(seed=12345))
    assert c.total == a.total
    assert c.kept + c.exact_duplicates + c.near_duplicates == c.total


@pytest.mark.parametrize("ngram", [2, 3, 5])
@pytest.mark.parametrize("num_perm", [32, 64, 128])
def test_accounting_invariants_various_configs(ngram: int, num_perm: int) -> None:
    docs = _corpus(120)
    rep = deduplicate_documents(docs, DedupConfig(ngram_size=ngram, num_perm=num_perm))
    assert rep.total == len(docs)
    assert rep.kept == len(rep.kept_indices)
    assert rep.kept + rep.exact_duplicates + rep.near_duplicates == rep.total
    assert len(rep.dropped_indices) == rep.exact_duplicates + rep.near_duplicates
    assert rep.kept_indices == sorted(rep.kept_indices)


# ---------------------------------------------------------------------------
# Python vs Rust parity
# ---------------------------------------------------------------------------


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)


@pytest.mark.parametrize("threshold", [0.5, 0.8, 0.95])
@pytest.mark.parametrize(("ngram", "num_perm"), [(3, 64), (2, 32), (4, 128)])
@pytest.mark.parametrize("jsonl", [False, True])
def test_python_rust_dedup_parity(
    rust_bin: str, tmp_path: Path, threshold: float, ngram: int, num_perm: int, jsonl: bool
) -> None:
    docs = _corpus()
    src = tmp_path / ("docs.jsonl" if jsonl else "docs.txt")
    if jsonl:
        src.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
        loaded = docs
    else:
        loaded = [" ".join(d.split()) for d in docs]
        loaded = [d for d in loaded if d]
        src.write_text("\n".join(loaded) + "\n", encoding="utf-8")

    opts = ["--threshold", str(threshold), "--ngram-size", str(ngram), "--num-perm", str(num_perm)]
    py_out, rs_out = tmp_path / "py.jsonl", tmp_path / "rs.jsonl"
    py = _run([shardmill_console_script(), "dedup", str(src), "-o", str(py_out), *opts])
    rs = _run([rust_bin, "dedup", str(src), "-o", str(rs_out), *opts])
    assert py.returncode == 0, py.stderr
    assert rs.returncode == 0, rs.stderr

    rep = deduplicate_documents(
        loaded, DedupConfig(ngram_size=ngram, num_perm=num_perm, jaccard_threshold=threshold)
    )
    expected = {
        "total": rep.total,
        "kept": rep.kept,
        "exact_duplicates": rep.exact_duplicates,
        "near_duplicates": rep.near_duplicates,
        "duplicate_rate": round(rep.duplicate_rate, 4),
    }
    assert json.loads(py.stdout) == expected
    assert json.loads(rs.stdout) == expected
    kept_rows = [{"text": loaded[i]} for i in rep.kept_indices]
    py_rows = [json.loads(x) for x in py_out.read_text(encoding="utf-8").splitlines() if x.strip()]
    rs_rows = [json.loads(x) for x in rs_out.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert py_rows == kept_rows
    assert rs_rows == kept_rows
    if threshold == 0.8 and ngram == 3:
        assert rep.exact_duplicates > 0


def test_rust_dedup_invalid_numbers_error(rust_bin: str, tmp_path: Path) -> None:
    src = tmp_path / "d.txt"
    src.write_text(BASE + "\n", encoding="utf-8")
    rs = _run([rust_bin, "dedup", str(src), "--num-perm", "abc"])
    assert rs.returncode != 0
