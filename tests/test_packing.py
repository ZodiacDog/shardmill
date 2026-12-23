# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Zero-waste sequence packing: best_fit_decreasing vs greedy_fit, oversized splitting, boundary
isolation, block-diagonal attention masks, padding-reduction stats, and Python vs Rust parity."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest
from _tools import shardmill_console_script

from shardmill.packing import (
    PackedBlock,
    build_block_diagonal_mask,
    pack_sequences,
    simple_tokenize,
)

ROOT = Path(__file__).resolve().parents[1]
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"


@pytest.fixture(scope="module")
def rust_bin() -> str:
    if not RUST_BIN.is_file():
        cargo = shutil.which("cargo")
        if cargo is None:
            pytest.fail("shardmill-rs missing and cargo unavailable")
        subprocess.run([cargo, "build", "--release"], cwd=ROOT / "rust", check=True, timeout=600)
    return str(RUST_BIN)


def seq(doc: int, n: int) -> list[int]:
    """Tokens tagged by document so leakage is detectable: token = 100 * (doc + 1) + position."""
    return [100 * (doc + 1) + i for i in range(n)]


def segments_of(block: PackedBlock) -> list[tuple[int, list[int]]]:
    out = []
    for start, end in block.attention_boundaries:
        ids = set(block.doc_ids[start:end])
        assert len(ids) == 1
        out.append((ids.pop(), block.tokens[start:end]))
    return out


def assert_block_invariants(block: PackedBlock, pad_token_id: int = 0) -> None:
    n = block.seq_len
    assert len(block.tokens) == n
    assert len(block.doc_ids) == n
    assert len(block.loss_mask) == n
    assert block.real_tokens == sum(e - s for s, e in block.attention_boundaries)
    assert block.padding_tokens == n - block.real_tokens
    assert block.tokens[block.real_tokens :] == [pad_token_id] * block.padding_tokens
    assert block.doc_ids[block.real_tokens :] == [-1] * block.padding_tokens
    assert block.loss_mask[block.real_tokens :] == [0] * block.padding_tokens
    assert block.cu_seqlens[0] == 0
    assert block.cu_seqlens[-1] == block.real_tokens
    assert block.cu_seqlens == [0] + [e for _, e in block.attention_boundaries]
    # Boundaries are contiguous, non-overlapping, ordered.
    prev = 0
    for s, e in block.attention_boundaries:
        assert s == prev and e > s
        prev = e
    assert 0.0 <= block.utilization <= 1.0


def assert_no_leakage(block: PackedBlock) -> None:
    mask = build_block_diagonal_mask(block)
    n = block.seq_len
    assert len(mask) == n and all(len(row) == n for row in mask)
    seg_of = [-1] * n
    for idx, (s, e) in enumerate(block.attention_boundaries):
        for p in range(s, e):
            seg_of[p] = idx
    for q in range(n):
        for k in range(n):
            if seg_of[q] == -1:
                assert mask[q][k] == 0, "padding query must not attend"
            elif k > q:
                assert mask[q][k] == 0, "future attention must be masked (causal)"
            elif seg_of[k] != seg_of[q]:
                assert mask[q][k] == 0, "cross-document or padding key leakage"
            else:
                assert mask[q][k] == 1
            if seg_of[k] == -1:
                assert mask[q][k] == 0, "attention to padding"


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def test_simple_tokenize_deterministic_and_eos() -> None:
    a = simple_tokenize("Hello, world!")
    b = simple_tokenize("Hello, world!")
    assert a == b
    assert len(a) == 5  # Hello , world ! + eos
    assert a[-1] == 1
    assert all(4 <= t < 50_257 for t in a[:-1])
    assert simple_tokenize("") == []
    assert simple_tokenize("   \n ") == []


def test_simple_tokenize_custom_vocab() -> None:
    toks = simple_tokenize("alpha beta gamma", vocab_size=64, eos_token_id=2)
    assert toks[-1] == 2
    assert all(4 <= t < 64 for t in toks[:-1])


# ---------------------------------------------------------------------------
# Basic packing
# ---------------------------------------------------------------------------


def test_bfd_packs_small_docs_together() -> None:
    seqs = [seq(i, n) for i, n in enumerate([6, 5, 4, 5])]
    res = pack_sequences(seqs, seq_len=10)
    assert res.stats is not None
    for b in res.blocks:
        assert_block_invariants(b)
        assert_no_leakage(b)
    assert res.stats.total_tokens == 20
    assert res.stats.docs_packed == 4
    assert res.stats.docs_skipped == 0
    assert res.stats.docs_split == 0
    assert res.stats.blocks_count == 2  # 20 tokens into blocks of 10 -> perfect fit
    assert res.stats.padding_tokens == 0
    assert res.stats.utilization_pct == 100.0
    assert res.stats.naive_blocks == 4
    assert res.stats.padding_reduction_pct == 100.0
    assert [b.block_id for b in res.blocks] == list(range(len(res.blocks)))


def test_all_tokens_preserved_exactly_once() -> None:
    rng = random.Random(3)
    seqs = [seq(i, rng.randint(1, 40)) for i in range(60)]
    for strategy in ("best_fit_decreasing", "greedy_fit"):
        res = pack_sequences(seqs, seq_len=32, strategy=strategy)  # type: ignore[arg-type]
        seen: dict[int, list[list[int]]] = {}
        for b in res.blocks:
            assert_block_invariants(b)
            for doc, toks in segments_of(b):
                seen.setdefault(doc, []).append(toks)
        for i, s in enumerate(seqs):
            if len(s) < 4:
                assert i not in seen
                continue
            pieces = seen[i]
            joined = [t for p in sorted(pieces, key=lambda piece: piece[0]) for t in p]
            if len(s) > 32 and len(s) % 32 and len(s) % 32 < 4:
                # A trailing split chunk shorter than min_tokens is intentionally dropped.
                assert joined == s[: len(s) - len(s) % 32], (strategy, i)
                continue
            assert joined == s, (strategy, i)


def test_short_sequences_skipped() -> None:
    seqs = [[1], [1, 2], [1, 2, 3], seq(3, 4), seq(4, 8)]
    res = pack_sequences(seqs, seq_len=16)
    assert res.stats is not None
    assert res.stats.docs_skipped == 3
    assert res.stats.docs_packed == 2
    docs = {d for b in res.blocks for d, _ in segments_of(b)}
    assert docs == {3, 4}


def test_custom_min_tokens() -> None:
    res = pack_sequences([seq(0, 5), seq(1, 6)], seq_len=16, min_tokens=6)
    assert res.stats is not None
    assert res.stats.docs_skipped == 1
    assert res.stats.docs_packed == 1


def test_empty_input() -> None:
    res = pack_sequences([], seq_len=16)
    assert res.blocks == []
    assert res.stats is not None
    assert res.stats.blocks_count == 0
    assert res.stats.utilization_pct == 0.0
    assert res.stats.padding_reduction_pct == 0.0


def test_invalid_seq_len() -> None:
    with pytest.raises(ValueError, match="seq_len"):
        pack_sequences([seq(0, 5)], seq_len=0)
    with pytest.raises(ValueError, match="seq_len"):
        pack_sequences([seq(0, 5)], seq_len=-3)


def test_custom_pad_token() -> None:
    res = pack_sequences([seq(0, 5)], seq_len=8, pad_token_id=99)
    assert_block_invariants(res.blocks[0], pad_token_id=99)
    assert res.blocks[0].tokens[-3:] == [99, 99, 99]


def test_loss_mask_first_token_per_doc() -> None:
    res = pack_sequences([seq(0, 4), seq(1, 4)], seq_len=8, mask_first_token_per_doc=True)
    assert len(res.blocks) == 1
    b = res.blocks[0]
    assert b.loss_mask == [0, 1, 1, 1, 0, 1, 1, 1]
    res2 = pack_sequences([seq(0, 4), seq(1, 4)], seq_len=8)
    assert res2.blocks[0].loss_mask == [1] * 8


def test_packed_block_dict_round_trip() -> None:
    res = pack_sequences([seq(0, 5), seq(1, 7), seq(2, 3)], seq_len=12)
    for b in res.blocks:
        d = b.to_dict()
        json.dumps(d)
        assert PackedBlock.from_dict(json.loads(json.dumps(d))) == b


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


def test_bfd_is_at_least_as_tight_as_greedy_on_adversarial_order() -> None:
    # Streaming order that defeats first-fit; BFD sorts decreasing first.
    lengths = [4, 7, 4, 6, 5, 5, 6, 8, 4, 7, 6, 4]
    seqs = [seq(i, n) for i, n in enumerate(lengths)]
    bfd = pack_sequences(seqs, seq_len=10, strategy="best_fit_decreasing")
    greedy = pack_sequences(seqs, seq_len=10, strategy="greedy_fit")
    assert bfd.stats is not None and greedy.stats is not None
    assert bfd.stats.total_tokens == greedy.stats.total_tokens == sum(lengths)
    assert bfd.stats.blocks_count <= greedy.stats.blocks_count
    assert sum(lengths) == 66
    assert bfd.stats.blocks_count * 10 >= 66
    for res in (bfd, greedy):
        for b in res.blocks:
            assert_block_invariants(b)
            assert_no_leakage(b)


def test_strategies_are_deterministic() -> None:
    rng = random.Random(9)
    seqs = [seq(i, rng.randint(4, 50)) for i in range(80)]
    for strategy in ("best_fit_decreasing", "greedy_fit"):
        a = pack_sequences(seqs, seq_len=64, strategy=strategy)  # type: ignore[arg-type]
        b = pack_sequences(seqs, seq_len=64, strategy=strategy)  # type: ignore[arg-type]
        assert a.blocks == b.blocks
        assert a.stats == b.stats


def test_greedy_fit_uses_first_fit_stream_order() -> None:
    # greedy keeps input order: 6 then 4 fill block 0 exactly; BFD would place 6 with 4 too.
    seqs = [seq(0, 6), seq(1, 4), seq(2, 5)]
    res = pack_sequences(seqs, seq_len=10, strategy="greedy_fit")
    first_docs = [d for d, _ in segments_of(res.blocks[0])]
    assert first_docs == [0, 1]


def test_bfd_orders_longest_first() -> None:
    seqs = [seq(0, 4), seq(1, 9), seq(2, 6)]
    res = pack_sequences(seqs, seq_len=10, strategy="best_fit_decreasing")
    assert segments_of(res.blocks[0])[0][0] == 1


# ---------------------------------------------------------------------------
# Splitting oversized documents
# ---------------------------------------------------------------------------


def test_oversized_document_split_into_chunks() -> None:
    long_doc = seq(0, 25)
    res = pack_sequences([long_doc, seq(1, 5)], seq_len=10)
    assert res.stats is not None
    assert res.stats.docs_split == 1
    pieces = []
    for b in res.blocks:
        assert_block_invariants(b)
        assert_no_leakage(b)
        for d, toks in segments_of(b):
            if d == 0:
                pieces.append((b.block_id, toks))
    joined = [t for _, p in sorted(pieces, key=lambda x: x[1][0]) for t in p]
    assert joined == long_doc
    assert sorted(len(p) for _, p in pieces) == [5, 10, 10]
    assert res.stats.total_tokens == 30


def test_exact_multiple_split() -> None:
    res = pack_sequences([seq(0, 30)], seq_len=10)
    assert res.stats is not None
    assert res.stats.docs_split == 1
    assert res.stats.blocks_count == 3
    assert res.stats.padding_tokens == 0


def test_split_tail_shorter_than_min_tokens_dropped_when_not_first() -> None:
    # 22 tokens -> chunks of 10, 10, 2; the trailing 2-token chunk is below min_tokens=4.
    res = pack_sequences([seq(0, 22)], seq_len=10)
    assert res.stats is not None
    kept = sum(len(t) for b in res.blocks for _, t in segments_of(b))
    assert kept == 20


# ---------------------------------------------------------------------------
# Boundary isolation
# ---------------------------------------------------------------------------


def test_boundary_mode_isolates_every_document() -> None:
    seqs = [seq(i, n) for i, n in enumerate([4, 5, 6, 30])]
    res = pack_sequences(seqs, seq_len=10, boundary_mode=True)
    assert res.stats is not None
    assert len(res.blocks) == res.stats.naive_blocks
    for b in res.blocks:
        assert_block_invariants(b)
        assert_no_leakage(b)
        assert len({d for d, _ in segments_of(b)}) == 1
        assert len(b.attention_boundaries) == 1
    assert res.stats.padding_tokens == res.stats.naive_padding_tokens
    assert res.stats.padding_reduction_pct == 0.0


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------


def test_block_diagonal_mask_exact_small_example() -> None:
    res = pack_sequences([seq(0, 4), seq(1, 4)], seq_len=10, strategy="greedy_fit")
    b = res.blocks[0]
    assert b.attention_boundaries == [(0, 4), (4, 8)]
    mask = build_block_diagonal_mask(b)
    expected = [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    assert mask == expected


def test_masks_never_leak_random_corpus() -> None:
    rng = random.Random(5)
    seqs = [seq(i, rng.randint(1, 70)) for i in range(100)]
    for strategy in ("best_fit_decreasing", "greedy_fit"):
        for boundary in (False, True):
            res = pack_sequences(seqs, seq_len=32, strategy=strategy, boundary_mode=boundary)  # type: ignore[arg-type]
            for b in res.blocks:
                assert_block_invariants(b)
                assert_no_leakage(b)
                # doc ids agree with boundaries
                for s, e in b.attention_boundaries:
                    assert len(set(b.doc_ids[s:e])) == 1


# ---------------------------------------------------------------------------
# Padding-reduction stats
# ---------------------------------------------------------------------------


def test_padding_stats_consistency() -> None:
    rng = random.Random(21)
    seqs = [seq(i, rng.randint(4, 30)) for i in range(150)]
    res = pack_sequences(seqs, seq_len=64)
    s = res.stats
    assert s is not None
    assert s.total_capacity == s.blocks_count * 64
    assert s.padding_tokens == s.total_capacity - s.total_tokens
    assert s.naive_blocks == s.docs_packed
    assert s.naive_padding_tokens == s.naive_blocks * 64 - s.total_tokens
    assert s.utilization_pct == pytest.approx(100.0 * s.total_tokens / s.total_capacity, abs=1e-4)
    expected_red = 100.0 * (s.naive_padding_tokens - s.padding_tokens) / s.naive_padding_tokens
    assert s.padding_reduction_pct == pytest.approx(expected_red, abs=1e-4)
    assert s.blocks_count < s.naive_blocks
    assert s.padding_reduction_pct > 50.0
    assert s.utilization_pct > s.naive_utilization_pct


# ---------------------------------------------------------------------------
# Python vs Rust parity
# ---------------------------------------------------------------------------

WORDS = ["shard", "mill", "packs", "tokens", "densely", "while", "keeping", "attention", "isolated", "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "training", "data", "quality", "verification", "deterministic", "pipeline"]


def _docs(n: int = 200, seed: int = 4) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.choice([0, 1, 3, 6, 10, 20, 45, 90, 200])
        out.append(" ".join(rng.choice(WORDS) for _ in range(k)))
    return [d for d in out if d]


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)


@pytest.mark.parametrize("strategy", ["best_fit_decreasing", "greedy_fit"])
@pytest.mark.parametrize("seq_len", [16, 64, 256])
@pytest.mark.parametrize("boundary", [False, True])
def test_python_rust_pack_parity(
    rust_bin: str, tmp_path: Path, strategy: str, seq_len: int, boundary: bool
) -> None:
    docs = _docs()
    src = tmp_path / "docs.jsonl"
    src.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
    opts = ["--seq-len", str(seq_len), "--strategy", strategy] + (["--boundary-mode"] if boundary else [])
    py = _run([shardmill_console_script(), "pack", str(src), *opts])
    rs = _run([rust_bin, "pack", str(src), *opts])
    assert py.returncode == 0, py.stderr
    assert rs.returncode == 0, rs.stderr
    res = pack_sequences(
        [simple_tokenize(d) for d in docs],
        seq_len=seq_len,
        strategy=strategy,  # type: ignore[arg-type]
        boundary_mode=boundary,
    )
    assert res.stats is not None
    expected = json.loads(json.dumps(res.stats.__dict__))
    assert json.loads(py.stdout) == expected
    assert json.loads(rs.stdout) == expected


def test_plain_text_input_pack_parity(rust_bin: str, tmp_path: Path) -> None:
    docs = _docs(80, seed=8)
    src = tmp_path / "docs.txt"
    src.write_text("\n".join(docs) + "\n", encoding="utf-8")
    py = _run([shardmill_console_script(), "pack", str(src), "--seq-len", "48"])
    rs = _run([rust_bin, "pack", str(src), "--seq-len", "48"])
    assert py.returncode == 0 and rs.returncode == 0
    assert json.loads(py.stdout) == json.loads(rs.stdout)


def test_rust_pack_invalid_strategy_and_seq_len(rust_bin: str, tmp_path: Path) -> None:
    src = tmp_path / "d.txt"
    src.write_text("some words here for packing test\n", encoding="utf-8")
    assert _run([rust_bin, "pack", str(src), "--strategy", "nope"]).returncode != 0
    assert _run([rust_bin, "pack", str(src), "--seq-len", "0"]).returncode != 0
