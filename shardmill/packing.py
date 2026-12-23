# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Zero-waste sequence packing with strict cross-document attention boundary metadata."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from . import policy

_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def simple_tokenize(text: str, vocab_size: int = 50_257, eos_token_id: int = 1) -> list[int]:
    """Deterministic zero-dependency hash tokenizer for offline packing & benchmarks."""
    toks: list[int] = []
    for match in _TOK_RE.findall(text):
        digest = hashlib.blake2b(match.encode("utf-8"), digest_size=4).digest()
        tid = (int.from_bytes(digest, "little") % (vocab_size - 4)) + 4
        toks.append(tid)
    if toks:
        toks.append(eos_token_id)
    return toks


@dataclass(frozen=True)
class PackedBlock:
    """One fixed-length training block with explicit document-boundary isolation."""

    block_id: int
    seq_len: int
    tokens: list[int]
    doc_ids: list[int]
    cu_seqlens: list[int]
    loss_mask: list[int]
    attention_boundaries: list[tuple[int, int]]
    real_tokens: int

    @property
    def padding_tokens(self) -> int:
        return self.seq_len - self.real_tokens

    @property
    def utilization(self) -> float:
        return (self.real_tokens / self.seq_len) if self.seq_len else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "seq_len": self.seq_len,
            "tokens": self.tokens,
            "doc_ids": self.doc_ids,
            "cu_seqlens": self.cu_seqlens,
            "loss_mask": self.loss_mask,
            "attention_boundaries": [list(b) for b in self.attention_boundaries],
            "real_tokens": self.real_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PackedBlock:
        bounds_raw = data["attention_boundaries"]
        assert isinstance(bounds_raw, list)
        bounds = [(int(b[0]), int(b[1])) for b in bounds_raw]
        return cls(
            block_id=int(data["block_id"]),  # type: ignore[arg-type]
            seq_len=int(data["seq_len"]),  # type: ignore[arg-type]
            tokens=[int(x) for x in data["tokens"]],  # type: ignore[union-attr]
            doc_ids=[int(x) for x in data["doc_ids"]],  # type: ignore[union-attr]
            cu_seqlens=[int(x) for x in data["cu_seqlens"]],  # type: ignore[union-attr]
            loss_mask=[int(x) for x in data["loss_mask"]],  # type: ignore[union-attr]
            attention_boundaries=bounds,
            real_tokens=int(data["real_tokens"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PackingStats:
    """Exact packing utilization and padding-waste comparison vs naive padding."""

    seq_len: int
    blocks_count: int
    docs_packed: int
    docs_skipped: int
    docs_split: int
    total_tokens: int
    total_capacity: int
    padding_tokens: int
    utilization_pct: float
    naive_blocks: int
    naive_padding_tokens: int
    naive_utilization_pct: float
    padding_reduction_pct: float


@dataclass
class PackingResult:
    blocks: list[PackedBlock] = field(default_factory=list)
    stats: PackingStats | None = None


@dataclass
class _Bin:
    segments: list[tuple[int, list[int]]] = field(default_factory=list)
    used: int = 0
    isolated: bool = False


def _finalize_bins(
    bins: list[_Bin],
    seq_len: int,
    pad_token_id: int,
    mask_first_token_per_doc: bool,
) -> list[PackedBlock]:
    blocks: list[PackedBlock] = []
    for block_id, b in enumerate(bins):
        tokens: list[int] = []
        doc_ids: list[int] = []
        loss_mask: list[int] = []
        cu_seqlens: list[int] = [0]
        boundaries: list[tuple[int, int]] = []
        offset = 0
        for doc_idx, seg in b.segments:
            seg_len = len(seg)
            tokens.extend(seg)
            doc_ids.extend([doc_idx] * seg_len)
            if mask_first_token_per_doc and seg_len > 0:
                loss_mask.append(0)
                loss_mask.extend([1] * (seg_len - 1))
            else:
                loss_mask.extend([1] * seg_len)
            boundaries.append((offset, offset + seg_len))
            offset += seg_len
            cu_seqlens.append(offset)

        real_tokens = offset
        pad_len = seq_len - real_tokens
        if pad_len > 0:
            tokens.extend([pad_token_id] * pad_len)
            doc_ids.extend([-1] * pad_len)
            loss_mask.extend([0] * pad_len)

        blocks.append(
            PackedBlock(
                block_id=block_id,
                seq_len=seq_len,
                tokens=tokens,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                loss_mask=loss_mask,
                attention_boundaries=boundaries,
                real_tokens=real_tokens,
            )
        )
    return blocks


def pack_sequences(
    sequences: Sequence[Sequence[int]],
    *,
    seq_len: int = 2048,
    strategy: Literal["best_fit_decreasing", "greedy_fit"] = "best_fit_decreasing",
    pad_token_id: int = 0,
    min_tokens: int = 4,
    boundary_mode: bool = False,
    mask_first_token_per_doc: bool = False,
) -> PackingResult:
    """Pack token sequences into fixed seq_len blocks with zero cross-doc leakage.

    Uses SCRAWL-parity pack_policy for skip / split / isolate / BFD decisions.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")

    docs_skipped = 0
    docs_split = 0
    docs_packed = 0
    prepared: list[tuple[int, list[int], int]] = []

    for doc_idx, seq in enumerate(sequences):
        toks = [int(t) for t in seq]
        len_cls = policy.seq_len_class(len(toks), seq_len, min_tokens=min_tokens)
        action, _ = policy.pack_policy(
            len_cls,
            0,
            1 if boundary_mode else 0,
            0,
        )
        if action == policy.PACK_SKIP:
            docs_skipped += 1
            continue
        docs_packed += 1
        if action == policy.PACK_SPLIT_AND_PACK:
            docs_split += 1
            for start in range(0, len(toks), seq_len):
                chunk = toks[start : start + seq_len]
                if len(chunk) >= min_tokens or start == 0:
                    sub_action = policy.PACK_ISOLATE_BLOCK if boundary_mode else policy.PACK_BFD
                    prepared.append((doc_idx, chunk, sub_action))
        else:
            prepared.append((doc_idx, toks, action))

    if strategy == "best_fit_decreasing":
        prepared.sort(key=lambda item: (-len(item[1]), item[0]))

    bins: list[_Bin] = []
    for doc_idx, seg, action in prepared:
        seg_len = len(seg)
        if action == policy.PACK_ISOLATE_BLOCK:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=True))
            continue

        best_idx = -1
        best_rem = seq_len + 1
        for i, b in enumerate(bins):
            if b.isolated:
                continue
            rem = seq_len - b.used
            if rem >= seg_len:
                if strategy == "greedy_fit":
                    best_idx = i
                    break
                after = rem - seg_len
                if after < best_rem:
                    best_rem = after
                    best_idx = i
                    if after == 0:
                        break
        if best_idx >= 0:
            bins[best_idx].segments.append((doc_idx, seg))
            bins[best_idx].used += seg_len
        else:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=False))

    blocks = _finalize_bins(bins, seq_len, pad_token_id, mask_first_token_per_doc)
    total_tokens = sum(b.real_tokens for b in blocks)
    total_capacity = len(blocks) * seq_len
    padding_tokens = total_capacity - total_tokens
    util_pct = (100.0 * total_tokens / total_capacity) if total_capacity else 0.0

    naive_blocks = len(prepared)
    naive_capacity = naive_blocks * seq_len
    naive_padding = naive_capacity - total_tokens
    naive_util_pct = (100.0 * total_tokens / naive_capacity) if naive_capacity else 0.0
    pad_reduction_pct = (
        100.0 * (naive_padding - padding_tokens) / naive_padding if naive_padding > 0 else 0.0
    )

    stats = PackingStats(
        seq_len=seq_len,
        blocks_count=len(blocks),
        docs_packed=docs_packed,
        docs_skipped=docs_skipped,
        docs_split=docs_split,
        total_tokens=total_tokens,
        total_capacity=total_capacity,
        padding_tokens=padding_tokens,
        utilization_pct=round(util_pct, 4),
        naive_blocks=naive_blocks,
        naive_padding_tokens=naive_padding,
        naive_utilization_pct=round(naive_util_pct, 4),
        padding_reduction_pct=round(pad_reduction_pct, 4),
    )
    return PackingResult(blocks=blocks, stats=stats)


def build_block_diagonal_mask(block: PackedBlock) -> list[list[int]]:
    """Build explicit causal block-diagonal attention mask (1=attend, 0=masked).

    Guarantees zero cross-document attention leakage and zero attention to padding.
    Intended for verification and small-seq tests (O(seq_len^2)).
    """
    n = block.seq_len
    mask = [[0] * n for _ in range(n)]
    for start, end in block.attention_boundaries:
        for q in range(start, end):
            for k in range(start, q + 1):
                mask[q][k] = 1
    return mask
