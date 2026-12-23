# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Tests for Stage 3: 7 packing strategies, multithreaded packing, bounded-memory streaming, and resumable checkpoints."""

from __future__ import annotations

from pathlib import Path

from shardmill.flux_shards import ShardReader
from shardmill.packing import build_block_diagonal_mask, pack_sequences
from shardmill.streaming import StreamingConfig, run_streaming_pipeline


def test_all_seven_packing_strategies_preserve_boundaries() -> None:
    seqs = [[(i % 97) + 4] * (8 + (i % 36)) for i in range(80)]
    for strat in ("bfd", "obfd", "ffd", "greedy", "bf", "wf", "spfhp"):
        res = pack_sequences(seqs, seq_len=64, strategy=strat)  # type: ignore[arg-type]
        assert res.stats is not None
        assert res.blocks
        assert res.stats.utilization_pct > 75.0
        for b in res.blocks:
            assert len(b.tokens) == 64
            assert b.cu_seqlens[0] == 0
            assert b.cu_seqlens[-1] == b.real_tokens
            # Verify no cross-document attention
            mask = build_block_diagonal_mask(b)
            for idx_a, (s_a, e_a) in enumerate(b.attention_boundaries):
                for idx_b, (s_b, e_b) in enumerate(b.attention_boundaries):
                    if idx_a != idx_b:
                        for q in range(s_a, e_a):
                            for k in range(s_b, e_b):
                                assert mask[q][k] == 0


def test_obfd_matches_bfd_utilization_and_multithreaded_deterministic() -> None:
    seqs = [[(i % 50) + 4] * (6 + (i % 29)) for i in range(200)]
    bfd = pack_sequences(seqs, seq_len=64, strategy="bfd")
    obfd = pack_sequences(seqs, seq_len=64, strategy="obfd")
    assert bfd.stats is not None and obfd.stats is not None
    assert obfd.stats.blocks_count == bfd.stats.blocks_count
    assert obfd.stats.utilization_pct == bfd.stats.utilization_pct

    mt1 = pack_sequences(seqs, seq_len=64, strategy="obfd", workers=4, chunk_size=50)
    mt2 = pack_sequences(seqs, seq_len=64, strategy="obfd", workers=4, chunk_size=50)
    assert mt1.blocks == mt2.blocks


def test_streaming_deterministic_across_workers_and_resumable(tmp_path: Path) -> None:
    docs = [
        f"Document {i} describes deterministic sequence packing, bounded-memory curation, "
        f"and binary FLUX shard streaming for independent developers and research labs."
        for i in range(45)
    ]

    out1 = tmp_path / "run_w1"
    out4 = tmp_path / "run_w4"
    cfg1 = StreamingConfig(seq_len=64, strategy="obfd", chunk_size=15, workers=1, blocks_per_shard=4)
    cfg4 = StreamingConfig(seq_len=64, strategy="obfd", chunk_size=15, workers=4, blocks_per_shard=4)

    rep1 = run_streaming_pipeline(docs, out1, cfg1)
    rep4 = run_streaming_pipeline(docs, out4, cfg4)

    assert rep1.manifest is not None and rep4.manifest is not None
    assert rep1.records_processed == 45
    assert rep1.blocks_written == rep4.blocks_written
    assert [s.sha256 for s in rep1.manifest.shards] == [s.sha256 for s in rep4.manifest.shards]

    # Verify shards are readable via ShardReader
    reader = ShardReader(out1)
    blocks = list(reader.iter_blocks())
    assert len(blocks) == rep1.blocks_written

    # Resumable pipeline: run first 20 docs, then resume with all 45 docs
    out_res = tmp_path / "run_resume"
    cfg_res = StreamingConfig(
        seq_len=64, strategy="obfd", chunk_size=10, workers=2, blocks_per_shard=4, resume=True
    )
    part1 = run_streaming_pipeline(docs[:20], out_res, cfg_res)
    assert part1.records_processed == 20
    part2 = run_streaming_pipeline(docs, out_res, cfg_res)
    assert part2.resumed_from_record == 20
    assert part2.records_processed == 45
    assert part2.blocks_written >= part1.blocks_written
    assert len(list(ShardReader(out_res).iter_blocks())) == part2.blocks_written


def test_streaming_resume_restores_dedup_history(tmp_path: Path) -> None:
    from shardmill.flux_shards import ShardReader
    from shardmill.streaming import StreamingConfig, run_streaming_pipeline

    first = [
        f"Streaming document {i} describes deterministic curation and packing pipelines for small labs {i * 3}."
        for i in range(200)
    ]
    second = [
        f"Later document {i} explains FLUX shard verification, decontamination, and dataset mixing {i * 5}."
        for i in range(200)
    ]
    # Duplicates after the checkpoint refer back to documents seen before it.
    docs = first + second + first[::2] + [d + " Extra note." for d in second[::3]]
    cfg = StreamingConfig(chunk_size=50, seq_len=128)

    full_dir = tmp_path / "full"
    full = run_streaming_pipeline(docs, full_dir, cfg)
    resumed_dir = tmp_path / "resumed"
    run_streaming_pipeline(docs[:200], resumed_dir, cfg)
    resumed = run_streaming_pipeline(docs, resumed_dir, cfg)

    assert resumed.resumed_from_record == 200
    assert resumed.exact_duplicates == full.exact_duplicates > 0
    assert resumed.near_duplicates == full.near_duplicates
    assert resumed.unique_docs_packed == full.unique_docs_packed
    a = [b.tokens for _, _, b in ShardReader(full_dir).iter_blocks()]
    b = [b.tokens for _, _, b in ShardReader(resumed_dir).iter_blocks()]
    assert a == b
