# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Length-only bin assignment: validity, determinism, and Rust/Python backend parity."""

from __future__ import annotations

import random

import pytest

from shardmill.packing import _native_pack_lib, pack_lengths

HAVE_NATIVE = _native_pack_lib() is not None


def _check_valid(lengths: list[int], bins: list[list[int]], seq_len: int) -> None:
    flat = sorted(i for b in bins for i in b)
    assert flat == [i for i, n in enumerate(lengths) if n > 0]
    assert all(sum(lengths[i] for i in b) <= seq_len for b in bins)
    assert all(b for b in bins)


@pytest.mark.parametrize("strategy", ["obfd", "bfd", "ffd"])
@pytest.mark.parametrize("seq_len", [64, 512, 2048])
def test_pack_lengths_valid_and_deterministic(strategy: str, seq_len: int) -> None:
    rng = random.Random(seq_len)
    lengths = [rng.randint(0, seq_len) for _ in range(1500)]
    bins = pack_lengths(lengths, seq_len, strategy)
    _check_valid(lengths, bins, seq_len)
    assert bins == pack_lengths(lengths, seq_len, strategy)


@pytest.mark.skipif(not HAVE_NATIVE, reason="shardmill Rust shared library not built")
@pytest.mark.parametrize("strategy", ["obfd", "bfd", "ffd", "best_fit_decreasing"])
def test_rust_and_python_backends_match(strategy: str) -> None:
    rng = random.Random(7)
    for _ in range(10):
        seq_len = rng.choice([32, 128, 2048])
        lengths = [rng.randint(0, seq_len) for _ in range(rng.randint(0, 2000))]
        rust = pack_lengths(lengths, seq_len, strategy, backend="rust")
        py = pack_lengths(lengths, seq_len, strategy, backend="python")
        assert sorted(sorted(b) for b in rust) == sorted(sorted(b) for b in py)
        _check_valid(lengths, rust, seq_len)


def test_pack_lengths_edge_cases() -> None:
    assert pack_lengths([], 2048) == []
    assert pack_lengths([0, 0], 2048) == []
    assert pack_lengths([2048, 2048], 2048, "ffd") == [[0], [1]]
    with pytest.raises(ValueError):
        pack_lengths([2049], 2048)
    with pytest.raises(ValueError):
        pack_lengths([-1], 2048)
    with pytest.raises(ValueError):
        pack_lengths([5], 2048, "wf")
    with pytest.raises(ValueError):
        pack_lengths([5], 0)
    with pytest.raises(ValueError):
        pack_lengths([5], 2048, backend="other")
