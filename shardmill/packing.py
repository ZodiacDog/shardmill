# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Zero-waste sequence packing with 7 strategies, multithreaded packing, and strict boundary isolation."""

from __future__ import annotations

import hashlib
import os
import re
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from . import policy

_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

PackingStrategy = Literal[
    "best_fit_decreasing",
    "bfd",
    "optimized_best_fit_decreasing",
    "obfd",
    "first_fit_decreasing",
    "ffd",
    "greedy_fit",
    "greedy",
    "best_fit_online",
    "bf",
    "worst_fit",
    "wf",
    "spfhp",
]

_STRATEGY_ALIASES: dict[str, str] = {
    "best_fit_decreasing": "best_fit_decreasing",
    "bfd": "best_fit_decreasing",
    "optimized_best_fit_decreasing": "obfd",
    "obfd": "obfd",
    "first_fit_decreasing": "ffd",
    "ffd": "ffd",
    "greedy_fit": "greedy_fit",
    "greedy": "greedy_fit",
    "best_fit_online": "bf",
    "bf": "bf",
    "worst_fit": "wf",
    "wf": "wf",
    "spfhp": "spfhp",
}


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


class _RemainingCapacityIndex:
    """Segment tree over remaining bin capacities [0..seq_len] for O(log L) Best-Fit lookup."""

    def __init__(self, seq_len: int) -> None:
        size = 1
        while size <= seq_len:
            size <<= 1
        self.size = size
        self.seq_len = seq_len
        self.tree = [0] * (2 * size)
        self.buckets: list[deque[int]] = [deque() for _ in range(seq_len + 1)]

    def _set_leaf(self, cap: int, non_empty: int) -> None:
        idx = self.size + cap
        if self.tree[idx] == non_empty:
            return
        self.tree[idx] = non_empty
        idx >>= 1
        while idx:
            self.tree[idx] = self.tree[idx << 1] | self.tree[(idx << 1) | 1]
            idx >>= 1

    def push(self, cap: int, bin_idx: int) -> None:
        if cap <= 0:
            return
        q = self.buckets[cap]
        was_empty = not q
        q.append(bin_idx)
        if was_empty:
            self._set_leaf(cap, 1)

    def pop_min_ge(self, need: int) -> tuple[int, int] | None:
        """Find smallest remaining capacity >= need with a non-empty bucket, pop its earliest bin."""
        if need > self.seq_len or self.tree[1] == 0:
            return None
        # Walk down from root to find leftmost non-empty leaf >= need
        cap = self._find_first_ge(1, 0, self.size - 1, need)
        if cap is None:
            return None
        q = self.buckets[cap]
        bin_idx = q.popleft()
        if not q:
            self._set_leaf(cap, 0)
        return (cap, bin_idx)

    def _find_first_ge(self, node: int, lo: int, hi: int, need: int) -> int | None:
        if hi < need or self.tree[node] == 0:
            return None
        if lo == hi:
            return lo if lo <= self.seq_len else None
        mid = (lo + hi) >> 1
        left = self._find_first_ge(node << 1, lo, mid, need)
        if left is not None:
            return left
        return self._find_first_ge((node << 1) | 1, mid + 1, hi, need)


def _pack_prepared_obfd(
    prepared: list[tuple[int, list[int], int]],
    seq_len: int,
    *,
    sort_decreasing: bool = True,
) -> list[_Bin]:
    items = (
        sorted(prepared, key=lambda item: (-len(item[1]), item[0]))
        if sort_decreasing
        else list(prepared)
    )
    bins: list[_Bin] = []
    index = _RemainingCapacityIndex(seq_len)
    for doc_idx, seg, action in items:
        seg_len = len(seg)
        if action == policy.PACK_ISOLATE_BLOCK:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=True))
            continue
        hit = index.pop_min_ge(seg_len)
        if hit is not None:
            old_rem, bin_idx = hit
            bins[bin_idx].segments.append((doc_idx, seg))
            bins[bin_idx].used += seg_len
            new_rem = old_rem - seg_len
            if new_rem > 0:
                index.push(new_rem, bin_idx)
        else:
            bin_idx = len(bins)
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=False))
            rem = seq_len - seg_len
            if rem > 0:
                index.push(rem, bin_idx)
    return bins


def _pack_prepared_spfhp(
    prepared: list[tuple[int, list[int], int]],
    seq_len: int,
) -> list[_Bin]:
    """Shortest-Pack-First Histogram Packing (O(N + L^2) deterministic histogram packer)."""
    bins: list[_Bin] = []
    by_len: list[list[tuple[int, list[int]]]] = [[] for _ in range(seq_len + 1)]
    for doc_idx, seg, action in prepared:
        if action == policy.PACK_ISOLATE_BLOCK:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=len(seg), isolated=True))
        else:
            by_len[len(seg)].append((doc_idx, seg))

    # Open packs grouped by remaining capacity (FIFO for determinism)
    open_by_rem: list[deque[int]] = [deque() for _ in range(seq_len + 1)]
    # Process lengths from largest to smallest; match into shortest-fit open pack
    for length in range(seq_len, 0, -1):
        bucket = by_len[length]
        if not bucket:
            continue
        for doc_idx, seg in bucket:
            # Find smallest remaining capacity >= length (tightest fit)
            placed = False
            for rem in range(length, seq_len + 1):
                if open_by_rem[rem]:
                    bidx = open_by_rem[rem].popleft()
                    bins[bidx].segments.append((doc_idx, seg))
                    bins[bidx].used += length
                    new_rem = rem - length
                    if new_rem > 0:
                        open_by_rem[new_rem].append(bidx)
                    placed = True
                    break
            if not placed:
                bidx = len(bins)
                bins.append(_Bin(segments=[(doc_idx, seg)], used=length, isolated=False))
                new_rem = seq_len - length
                if new_rem > 0:
                    open_by_rem[new_rem].append(bidx)
    return bins


def _pack_prepared_linear(
    prepared: list[tuple[int, list[int], int]],
    seq_len: int,
    resolved: str,
) -> list[_Bin]:
    items = list(prepared)
    if resolved in ("best_fit_decreasing", "ffd"):
        items.sort(key=lambda item: (-len(item[1]), item[0]))

    bins: list[_Bin] = []
    for doc_idx, seg, action in items:
        seg_len = len(seg)
        if action == policy.PACK_ISOLATE_BLOCK:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=True))
            continue

        best_idx = -1
        best_rem = -1 if resolved == "wf" else (seq_len + 1)
        for i, b in enumerate(bins):
            if b.isolated:
                continue
            rem = seq_len - b.used
            if rem >= seg_len:
                if resolved in ("greedy_fit", "ffd"):
                    best_idx = i
                    break
                after = rem - seg_len
                if resolved == "wf":
                    if after > best_rem:
                        best_rem = after
                        best_idx = i
                elif after < best_rem:
                    best_rem = after
                    best_idx = i
                    if after == 0:
                        break
        if best_idx >= 0:
            bins[best_idx].segments.append((doc_idx, seg))
            bins[best_idx].used += seg_len
        else:
            bins.append(_Bin(segments=[(doc_idx, seg)], used=seg_len, isolated=False))
    return bins


def _finalize_bins(
    bins: list[_Bin],
    seq_len: int,
    pad_token_id: int,
    mask_first_token_per_doc: bool,
    start_block_id: int = 0,
) -> list[PackedBlock]:
    blocks: list[PackedBlock] = []
    for offset_id, b in enumerate(bins):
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
                block_id=start_block_id + offset_id,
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


def _pack_prepared_chunk(
    prepared: list[tuple[int, list[int], int]],
    seq_len: int,
    resolved: str,
) -> list[_Bin]:
    if resolved == "obfd":
        return _pack_prepared_obfd(prepared, seq_len, sort_decreasing=True)
    if resolved == "bf":
        return _pack_prepared_obfd(prepared, seq_len, sort_decreasing=False)
    if resolved == "spfhp":
        return _pack_prepared_spfhp(prepared, seq_len)
    return _pack_prepared_linear(prepared, seq_len, resolved)


def pack_sequences(
    sequences: Sequence[Sequence[int]],
    *,
    seq_len: int = 2048,
    strategy: PackingStrategy = "best_fit_decreasing",
    pad_token_id: int = 0,
    min_tokens: int = 4,
    boundary_mode: bool = False,
    mask_first_token_per_doc: bool = False,
    workers: int = 1,
    chunk_size: int = 4096,
) -> PackingResult:
    """Pack token sequences into fixed seq_len blocks with zero cross-doc leakage.

    Strategies: best_fit_decreasing (bfd), optimized_best_fit_decreasing (obfd),
    first_fit_decreasing (ffd), greedy_fit (greedy), best_fit_online (bf),
    worst_fit (wf), and spfhp (Shortest-Pack-First Histogram Packing).
    Uses SCRAWL-parity pack_policy for skip / split / isolate / pack decisions.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    if workers <= 0:
        raise ValueError("workers must be >= 1")
    resolved = _STRATEGY_ALIASES.get(strategy)
    if resolved is None:
        raise ValueError(f"Unknown packing strategy: {strategy!r}")

    docs_skipped = 0
    docs_split = 0
    docs_packed = 0
    prepared: list[tuple[int, list[int], int]] = []

    for doc_idx, seq in enumerate(sequences):
        # Fast path: a plain list of ints is copied with a slice. Other inputs
        # (tuples, numpy arrays, numeric strings) keep the per-item int() conversion.
        if type(seq) is list and (not seq or type(seq[0]) is int):
            toks = seq[:]
        else:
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

    if workers > 1 and len(prepared) > chunk_size:
        chunks = [prepared[i : i + chunk_size] for i in range(0, len(prepared), chunk_size)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            chunk_bins = list(pool.map(lambda c: _pack_prepared_chunk(c, seq_len, resolved), chunks))
        bins: list[_Bin] = [b for group in chunk_bins for b in group]
    else:
        bins = _pack_prepared_chunk(prepared, seq_len, resolved)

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

# ---------------------------------------------------------------------------
# Length-only bin assignment
# ---------------------------------------------------------------------------

_LENGTH_STRATEGIES = {
    "optimized_best_fit_decreasing": 0,
    "obfd": 0,
    "best_fit_decreasing": 1,
    "bfd": 1,
    "first_fit_decreasing": 2,
    "ffd": 2,
}
_NATIVE_PACK: Any = None


def _native_pack_lib() -> Any:
    """Load the shardmill Rust cdylib for length-only packing, or return None."""
    global _NATIVE_PACK
    if _NATIVE_PACK is not None:
        return _NATIVE_PACK or None
    import ctypes
    import sys

    names = {"darwin": "libshardmill.dylib", "win32": "shardmill.dll"}
    lib_name = names.get(sys.platform, "libshardmill.so")
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("SHARDMILL_NATIVE_LIB", ""),
        os.path.join(here, "_native", lib_name),
        os.path.join(os.path.dirname(here), "rust", "target", "release", lib_name),
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            fn = lib.shardmill_pack_lengths
        except (OSError, AttributeError):
            continue
        fn.restype = ctypes.c_int32
        fn.argtypes = (
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_size_t),
        )
        _NATIVE_PACK = lib
        return lib
    _NATIVE_PACK = False
    return None


def _pack_lengths_python(lengths: list[int], seq_len: int, code: int) -> list[list[int]]:
    order = sorted((i for i in range(len(lengths)) if lengths[i] > 0), key=lambda i: (-lengths[i], i))
    bins: list[list[int]] = []
    if code in (0, 1):
        index = _RemainingCapacityIndex(seq_len)
        for i in order:
            n = lengths[i]
            hit = index.pop_min_ge(n)
            if hit is not None:
                old_rem, b = hit
                bins[b].append(i)
                index.push(old_rem - n, b)
            else:
                b = len(bins)
                bins.append([i])
                index.push(seq_len - n, b)
        return bins
    used: list[int] = []
    for i in order:
        n = lengths[i]
        for b in range(len(bins)):
            if seq_len - used[b] >= n:
                bins[b].append(i)
                used[b] += n
                break
        else:
            bins.append([i])
            used.append(n)
    return bins


def pack_lengths(
    lengths: Sequence[int],
    seq_len: int = 2048,
    strategy: str = "obfd",
    *,
    backend: str = "auto",
) -> list[list[int]]:
    """Assign sequences to fixed-capacity bins using only their integer lengths.

    This does the same work as dedicated length-only packers: it returns one list
    of input indices per bin and builds no token, mask, or boundary arrays.
    Strategies: obfd, bfd, ffd (aliases accepted). Lengths above ``seq_len``
    raise ValueError; zero-length items are skipped.

    ``backend="auto"`` uses the Rust core through ctypes when its shared library
    is available (``SHARDMILL_NATIVE_LIB``, ``shardmill/_native/``, or
    ``rust/target/release/``) and falls back to pure Python otherwise.
    ``backend="python"`` forces pure Python; ``backend="rust"`` requires Rust.
    Both backends return identical bin assignments.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    code = _LENGTH_STRATEGIES.get(strategy)
    if code is None:
        raise ValueError(f"pack_lengths supports obfd, bfd, and ffd, not {strategy!r}")
    if backend not in ("auto", "python", "rust"):
        raise ValueError("backend must be 'auto', 'python', or 'rust'")
    import array

    try:
        src = array.array("I", lengths)
    except (TypeError, OverflowError):
        lens = [int(n) for n in lengths]
        for i, n in enumerate(lens):
            if n < 0:
                raise ValueError(f"negative length at index {i}") from None
        src = array.array("I", lens)
    if src and max(src) > seq_len:
        for i, n in enumerate(src):
            if n > seq_len:
                raise ValueError(f"length {n} at index {i} exceeds seq_len {seq_len}")
    n = len(src)
    lib = None if backend == "python" else _native_pack_lib()
    if lib is None and backend == "rust":
        raise RuntimeError("shardmill Rust shared library not found")
    if lib is None or n == 0:
        return _pack_lengths_python(src.tolist(), seq_len, code) if n else []
    import ctypes

    out = array.array("I", bytes(4 * n))
    count = ctypes.c_size_t(0)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    rc = lib.shardmill_pack_lengths(
        ctypes.cast(src.buffer_info()[0], u32p),
        n,
        seq_len,
        code,
        ctypes.cast(out.buffer_info()[0], u32p),
        ctypes.byref(count),
    )
    if rc != 0:
        raise RuntimeError(f"shardmill_pack_lengths failed with status {rc}")
    bins: list[list[int]] = [[] for _ in range(count.value)]
    appenders = [x.append for x in bins]
    for i, b in enumerate(out):
        if b != 0xFFFFFFFF:
            appenders[b](i)
    return bins
