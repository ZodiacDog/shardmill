# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Bounded-memory streaming, deterministic multi-core parallelism, and resumable FLUX pipelines."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._vendor.flux_protocol import encode
from .curation import CurationConfig, curate_document
from .dedup import (
    DedupConfig,
    _choose_bands,
    _permutation_coeffs,
    exact_hash,
    exact_jaccard,
    minhash_signature,
    signature_jaccard,
    word_shingles,
)
from .flux_shards import SHARD_DICTIONARY, ShardEntry, ShardManifest, _encode_block
from .packing import PackedBlock, PackingStrategy, pack_sequences, simple_tokenize
from .readers import iter_documents
from .tokenizer import BPETokenizer


@dataclass(frozen=True)
class StreamingConfig:
    """Configuration for bounded-memory deterministic streaming pipelines."""

    seq_len: int = 2048
    strategy: PackingStrategy = "obfd"
    chunk_size: int = 1024
    workers: int = 1
    blocks_per_shard: int = 64
    compress: bool = True
    hmac_key: bytes | None = None
    max_dedup_memory_docs: int = 200_000
    curation_config: CurationConfig = field(default_factory=CurationConfig)
    dedup_config: DedupConfig = field(default_factory=DedupConfig)
    use_bpe: bool = True
    tokenizer_spec: str | None = None
    min_tokens: int = 4
    boundary_mode: bool = False
    mask_first_token_per_doc: bool = False
    resume: bool = True


@dataclass
class StreamingReport:
    """Summary of a completed or resumed streaming pipeline run."""

    records_processed: int = 0
    kept_after_curation: int = 0
    dropped_by_curation: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    unique_docs_packed: int = 0
    shards_written: int = 0
    blocks_written: int = 0
    total_real_tokens: int = 0
    resumed_from_record: int = 0
    manifest: ShardManifest | None = None


class BoundedStreamingDedup:
    """Deterministic bounded-memory exact SHA-256 + MinHash LSH deduplicator."""

    def __init__(self, config: DedupConfig | None = None, *, max_docs: int = 200_000) -> None:
        self.cfg = config or DedupConfig()
        self.max_docs = max(1, max_docs)
        if self.cfg.bands is not None:
            if self.cfg.num_perm % self.cfg.bands != 0:
                raise ValueError("num_perm must be divisible by bands")
            self.bands = self.cfg.bands
            self.rows = self.cfg.num_perm // self.bands
        else:
            self.bands, self.rows = _choose_bands(self.cfg.num_perm, self.cfg.jaccard_threshold)
        self.coeffs = _permutation_coeffs(self.cfg.num_perm, self.cfg.seed)
        self._exact: OrderedDict[str, int] = OrderedDict()
        self._entries: OrderedDict[int, tuple[tuple[int, ...], set[int] | None, list[tuple[int, ...]]]] = OrderedDict()
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(self.bands)]
        self._next_id = 0

    def _evict_oldest(self) -> None:
        if len(self._exact) > self.max_docs:
            self._exact.popitem(last=False)
        if len(self._entries) > self.max_docs:
            old_id, (_, _, bkeys) = self._entries.popitem(last=False)
            for b, key in enumerate(bkeys):
                lst = self._buckets[b].get(key)
                if lst:
                    try:
                        lst.remove(old_id)
                    except ValueError:
                        pass
                    if not lst:
                        del self._buckets[b][key]

    def check_and_add(self, text: str) -> str | None:
        """Return None if unique (and insert), or 'exact' / 'near' if duplicate."""
        digest = exact_hash(text)
        if digest in self._exact:
            return "exact"

        shingles = word_shingles(text, self.cfg.ngram_size)
        sig = minhash_signature(
            shingles,
            num_perm=self.cfg.num_perm,
            seed=self.cfg.seed,
            coeffs=self.coeffs,
        )
        candidates: set[int] = set()
        band_keys: list[tuple[int, ...]] = []
        for b in range(self.bands):
            start = b * self.rows
            key = sig[start : start + self.rows]
            band_keys.append(key)
            hits = self._buckets[b].get(key)
            if hits:
                candidates.update(hits)

        for cand in sorted(candidates):
            entry = self._entries.get(cand)
            if entry is None:
                continue
            cand_sig, cand_shingles, _ = entry
            sim = (
                exact_jaccard(shingles, cand_shingles)
                if (self.cfg.verify_exact_jaccard and cand_shingles is not None)
                else signature_jaccard(sig, cand_sig)
            )
            if sim >= self.cfg.jaccard_threshold:
                return "near"

        doc_id = self._next_id
        self._next_id += 1
        self._exact[digest] = doc_id
        stored_shingles = shingles if self.cfg.verify_exact_jaccard else None
        self._entries[doc_id] = (sig, stored_shingles, band_keys)
        for b, key in enumerate(band_keys):
            self._buckets[b].setdefault(key, []).append(doc_id)
        self._evict_oldest()
        return None


    def state_dict(self) -> dict[str, Any]:
        """Serialize the bounded dedup index so a resumed run keeps duplicate history."""
        return {
            "next_id": self._next_id,
            "exact": [[digest, doc_id] for digest, doc_id in self._exact.items()],
            "entries": [
                [
                    doc_id,
                    list(sig),
                    sorted(shingles) if shingles is not None else None,
                    [list(k) for k in bkeys],
                ]
                for doc_id, (sig, shingles, bkeys) in self._entries.items()
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a dedup index previously produced by :meth:`state_dict`."""
        self._next_id = int(state.get("next_id", 0))
        self._exact = OrderedDict((str(d), int(i)) for d, i in state.get("exact", []))
        self._entries = OrderedDict()
        self._buckets = [{} for _ in range(self.bands)]
        for doc_id, sig, shingles, bkeys in state.get("entries", []):
            keys = [tuple(int(x) for x in k) for k in bkeys]
            self._entries[int(doc_id)] = (
                tuple(int(x) for x in sig),
                set(int(x) for x in shingles) if shingles is not None else None,
                keys,
            )
            for b, key in enumerate(keys):
                self._buckets[b].setdefault(key, []).append(int(doc_id))


def _write_single_shard(
    blocks: list[PackedBlock],
    output_dir: Path,
    shard_idx: int,
    seq_len: int,
    compress: bool,
    hmac_key: bytes | None,
) -> ShardEntry:
    payload = {
        "format": "shardmill.flux.v1",
        "shard_index": shard_idx,
        "seq_len": seq_len,
        "compressed": compress,
        "blocks": [_encode_block(b, compress) for b in blocks],
    }
    frame = encode(payload, dictionary=SHARD_DICTIONARY, key=hmac_key)
    fname = f"shard-{shard_idx:05d}.flx"
    (output_dir / fname).write_bytes(frame)
    digest = hashlib.sha256(frame).hexdigest()
    real_toks = sum(b.real_tokens for b in blocks)
    cap = sum(b.seq_len for b in blocks)
    return ShardEntry(
        shard_index=shard_idx,
        filename=fname,
        blocks_count=len(blocks),
        real_tokens=real_toks,
        total_capacity=cap,
        byte_size=len(frame),
        sha256=digest,
    )


def _save_checkpoint(checkpoint_path: Path, state: dict[str, Any]) -> None:
    tmp = checkpoint_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, checkpoint_path)


def _curate_and_tokenize_item(
    args: tuple[int, str, CurationConfig, BPETokenizer | None],
) -> tuple[int, bool, str, list[int]]:
    idx, text, cur_cfg, bpe = args
    rec = curate_document(text, doc_index=idx, config=cur_cfg)
    if not rec.kept:
        return (idx, False, "", [])
    toks = bpe.encode(rec.text, add_eos=True) if bpe is not None else simple_tokenize(rec.text)
    return (idx, True, rec.text, toks)


def run_streaming_pipeline(
    documents: Iterable[str],
    output_dir: str | os.PathLike[str],
    config: StreamingConfig | None = None,
    *,
    checkpoint_path: str | os.PathLike[str] | None = None,
) -> StreamingReport:
    """Stream documents in bounded memory with deterministic multi-core curation/tokenization and resumable FLUX output.

    Produces identical shards regardless of worker count (workers=1 vs workers=N).
    """
    cfg = config or StreamingConfig()
    if cfg.workers <= 0:
        raise ValueError("workers must be >= 1")
    if cfg.chunk_size <= 0:
        raise ValueError("chunk_size must be >= 1")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else (out_path / "checkpoint.json")

    bpe: BPETokenizer | None = None
    if cfg.use_bpe:
        if cfg.tokenizer_spec:
            from .tokenizer import load_tokenizer

            bpe = load_tokenizer(cfg.tokenizer_spec)
        else:
            bpe = BPETokenizer.builtin()

    report = StreamingReport()
    entries: list[ShardEntry] = []
    next_block_id = 0
    skip_records = 0
    dedup_resume_state: dict[str, Any] | None = None

    if cfg.resume and ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        skip_records = int(saved.get("records_processed", 0))
        report.records_processed = skip_records
        if "dedup_state" in saved:
            dedup_resume_state = saved["dedup_state"]
        report.resumed_from_record = skip_records
        report.kept_after_curation = int(saved.get("kept_after_curation", 0))
        report.dropped_by_curation = int(saved.get("dropped_by_curation", 0))
        report.exact_duplicates = int(saved.get("exact_duplicates", 0))
        report.near_duplicates = int(saved.get("near_duplicates", 0))
        report.unique_docs_packed = int(saved.get("unique_docs_packed", 0))
        report.shards_written = int(saved.get("shards_written", 0))
        report.blocks_written = int(saved.get("blocks_written", 0))
        report.total_real_tokens = int(saved.get("total_real_tokens", 0))
        next_block_id = report.blocks_written
        for s in saved.get("shards", []):
            entries.append(
                ShardEntry(
                    shard_index=int(s["shard_index"]),
                    filename=str(s["filename"]),
                    blocks_count=int(s["blocks_count"]),
                    real_tokens=int(s["real_tokens"]),
                    total_capacity=int(s["total_capacity"]),
                    byte_size=int(s["byte_size"]),
                    sha256=str(s["sha256"]),
                )
            )

    dedup = BoundedStreamingDedup(cfg.dedup_config, max_docs=cfg.max_dedup_memory_docs)
    if dedup_resume_state is not None:
        dedup.load_state_dict(dedup_resume_state)
    pending_blocks: list[PackedBlock] = []
    pad_id = bpe.pad_id if bpe is not None else 0

    def flush_full_shards(*, flush_all: bool = False) -> None:
        nonlocal pending_blocks
        while len(pending_blocks) >= cfg.blocks_per_shard or (flush_all and pending_blocks):
            take = pending_blocks[: cfg.blocks_per_shard]
            pending_blocks = pending_blocks[cfg.blocks_per_shard :]
            shard_idx = len(entries)
            entry = _write_single_shard(
                take, out_path, shard_idx, cfg.seq_len, cfg.compress, cfg.hmac_key
            )
            entries.append(entry)
            report.shards_written += 1
            report.blocks_written += entry.blocks_count
            report.total_real_tokens += entry.real_tokens

    def persist_ckpt() -> None:
        _save_checkpoint(
            ckpt_path,
            {
                "records_processed": report.records_processed,
                "kept_after_curation": report.kept_after_curation,
                "dropped_by_curation": report.dropped_by_curation,
                "exact_duplicates": report.exact_duplicates,
                "near_duplicates": report.near_duplicates,
                "unique_docs_packed": report.unique_docs_packed,
                "shards_written": report.shards_written,
                "blocks_written": report.blocks_written,
                "total_real_tokens": report.total_real_tokens,
                "dedup_state": dedup.state_dict(),
                "shards": [
                    {
                        "shard_index": s.shard_index,
                        "filename": s.filename,
                        "blocks_count": s.blocks_count,
                        "real_tokens": s.real_tokens,
                        "total_capacity": s.total_capacity,
                        "byte_size": s.byte_size,
                        "sha256": s.sha256,
                    }
                    for s in entries
                ],
            },
        )

    def process_chunk(chunk: list[tuple[int, str]], pool: ThreadPoolExecutor | None) -> None:
        nonlocal next_block_id
        tasks = [(idx, txt, cfg.curation_config, bpe) for idx, txt in chunk]
        if pool is not None:
            results = list(pool.map(_curate_and_tokenize_item, tasks))
        else:
            results = [_curate_and_tokenize_item(t) for t in tasks]

        # Reassemble in exact deterministic input order
        results.sort(key=lambda r: r[0])
        chunk_seqs: list[list[int]] = []
        for _, kept, cleaned, toks in results:
            report.records_processed += 1
            if not kept:
                report.dropped_by_curation += 1
                continue
            report.kept_after_curation += 1
            dup_kind = dedup.check_and_add(cleaned)
            if dup_kind == "exact":
                report.exact_duplicates += 1
                continue
            if dup_kind == "near":
                report.near_duplicates += 1
                continue
            report.unique_docs_packed += 1
            chunk_seqs.append(toks)

        if chunk_seqs:
            pres = pack_sequences(
                chunk_seqs,
                seq_len=cfg.seq_len,
                strategy=cfg.strategy,
                pad_token_id=pad_id,
                min_tokens=cfg.min_tokens,
                boundary_mode=cfg.boundary_mode,
                mask_first_token_per_doc=cfg.mask_first_token_per_doc,
            )
            for b in pres.blocks:
                pending_blocks.append(
                    PackedBlock(
                        block_id=next_block_id,
                        seq_len=b.seq_len,
                        tokens=b.tokens,
                        doc_ids=b.doc_ids,
                        cu_seqlens=b.cu_seqlens,
                        loss_mask=b.loss_mask,
                        attention_boundaries=b.attention_boundaries,
                        real_tokens=b.real_tokens,
                    )
                )
                next_block_id += 1
            flush_full_shards(flush_all=False)
        persist_ckpt()

    pool = ThreadPoolExecutor(max_workers=cfg.workers) if cfg.workers > 1 else None
    try:
        chunk: list[tuple[int, str]] = []
        for global_idx, text in enumerate(documents):
            if global_idx < skip_records:
                continue
            chunk.append((global_idx, text))
            if len(chunk) >= cfg.chunk_size:
                process_chunk(chunk, pool)
                chunk = []
        if chunk:
            process_chunk(chunk, pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    flush_full_shards(flush_all=True)
    persist_ckpt()

    manifest = ShardManifest(
        version="1.0",
        flux_version="2.1.0",
        seq_len=cfg.seq_len,
        compressed=cfg.compress,
        signed=cfg.hmac_key is not None,
        total_shards=len(entries),
        total_blocks=report.blocks_written,
        total_real_tokens=report.total_real_tokens,
        total_bytes=sum(s.byte_size for s in entries),
        shards=entries,
    )
    (out_path / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report.manifest = manifest
    return report


def stream_file_to_shards(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config: StreamingConfig | None = None,
    *,
    fmt: str = "auto",
    text_field: str = "text",
) -> StreamingReport:
    """Convenience wrapper to stream any supported file/directory directly into FLUX shards."""
    docs = (rec.text for rec in iter_documents(input_path, fmt=fmt, text_field=text_field))
    return run_streaming_pipeline(docs, output_dir, config)
