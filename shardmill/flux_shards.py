# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""FLUX 2.1.0 binary shard writer/reader with CRC-32, optional HMAC-SHA256, and resumable streaming."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._vendor.flux_protocol import FluxDictionary, FluxError, decode, encode
from .packing import PackedBlock

SHARD_DICTIONARY = FluxDictionary(
    [
        "format",
        "shardmill.flux.v1",
        "shard_index",
        "seq_len",
        "compressed",
        "blocks",
        "block_id",
        "real_tokens",
        "tokens_b",
        "doc_ids_b",
        "cu_seqlens_b",
        "loss_mask_b",
        "boundaries_b",
    ]
)


class ShardIntegrityError(RuntimeError):
    """Raised when a FLUX shard fails SHA-256, CRC-32, or HMAC-SHA256 verification."""


@dataclass(frozen=True)
class ShardEntry:
    shard_index: int
    filename: str
    blocks_count: int
    real_tokens: int
    total_capacity: int
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class ShardManifest:
    version: str
    flux_version: str
    seq_len: int
    compressed: bool
    signed: bool
    total_shards: int
    total_blocks: int
    total_real_tokens: int
    total_bytes: int
    shards: list[ShardEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "flux_version": self.flux_version,
            "seq_len": self.seq_len,
            "compressed": self.compressed,
            "signed": self.signed,
            "total_shards": self.total_shards,
            "total_blocks": self.total_blocks,
            "total_real_tokens": self.total_real_tokens,
            "total_bytes": self.total_bytes,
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
                for s in self.shards
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardManifest:
        return cls(
            version=str(data["version"]),
            flux_version=str(data["flux_version"]),
            seq_len=int(data["seq_len"]),
            compressed=bool(data["compressed"]),
            signed=bool(data["signed"]),
            total_shards=int(data["total_shards"]),
            total_blocks=int(data["total_blocks"]),
            total_real_tokens=int(data["total_real_tokens"]),
            total_bytes=int(data["total_bytes"]),
            shards=[
                ShardEntry(
                    shard_index=int(s["shard_index"]),
                    filename=str(s["filename"]),
                    blocks_count=int(s["blocks_count"]),
                    real_tokens=int(s["real_tokens"]),
                    total_capacity=int(s["total_capacity"]),
                    byte_size=int(s["byte_size"]),
                    sha256=str(s["sha256"]),
                )
                for s in data["shards"]
            ],
        )


def _pack_u32_list(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *vals) if vals else b""


def _unpack_u32_list(raw: bytes) -> list[int]:
    if not raw:
        return []
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}I", raw))


def _pack_i32_list(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals) if vals else b""


def _unpack_i32_list(raw: bytes) -> list[int]:
    if not raw:
        return []
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}i", raw))


def _pack_bits(bits: Sequence[int]) -> bytes:
    n = len(bits)
    out = bytearray((n + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _unpack_bits(raw: bytes, n: int) -> list[int]:
    return [1 if (raw[i >> 3] & (1 << (i & 7))) else 0 for i in range(n)]


def _encode_block(block: PackedBlock, compress: bool) -> dict[str, Any]:
    tok_bytes = _pack_u32_list(block.tokens)
    doc_bytes = _pack_i32_list(block.doc_ids)
    cu_bytes = _pack_u32_list(block.cu_seqlens)
    mask_bytes = _pack_bits(block.loss_mask)
    flat_bounds = [x for pair in block.attention_boundaries for x in pair]
    bound_bytes = _pack_u32_list(flat_bounds)

    if compress:
        tok_bytes = zlib.compress(tok_bytes, level=6)
        doc_bytes = zlib.compress(doc_bytes, level=6)
        mask_bytes = zlib.compress(mask_bytes, level=6)

    return {
        "block_id": block.block_id,
        "seq_len": block.seq_len,
        "real_tokens": block.real_tokens,
        "tokens_b": tok_bytes,
        "doc_ids_b": doc_bytes,
        "cu_seqlens_b": cu_bytes,
        "loss_mask_b": mask_bytes,
        "boundaries_b": bound_bytes,
    }


def _decode_block(item: dict[str, Any], compressed: bool) -> PackedBlock:
    seq_len = int(item["seq_len"])
    tok_bytes: bytes = item["tokens_b"]
    doc_bytes: bytes = item["doc_ids_b"]
    mask_bytes: bytes = item["loss_mask_b"]
    if compressed:
        tok_bytes = zlib.decompress(tok_bytes)
        doc_bytes = zlib.decompress(doc_bytes)
        mask_bytes = zlib.decompress(mask_bytes)

    flat_bounds = _unpack_u32_list(item["boundaries_b"])
    bounds = [(flat_bounds[i], flat_bounds[i + 1]) for i in range(0, len(flat_bounds), 2)]
    return PackedBlock(
        block_id=int(item["block_id"]),
        seq_len=seq_len,
        tokens=_unpack_u32_list(tok_bytes),
        doc_ids=_unpack_i32_list(doc_bytes),
        cu_seqlens=_unpack_u32_list(item["cu_seqlens_b"]),
        loss_mask=_unpack_bits(mask_bytes, seq_len),
        attention_boundaries=bounds,
        real_tokens=int(item["real_tokens"]),
    )


def write_flux_shards(
    blocks: Sequence[PackedBlock],
    output_dir: str | os.PathLike[str],
    *,
    blocks_per_shard: int = 64,
    compress: bool = True,
    hmac_key: bytes | None = None,
) -> ShardManifest:
    """Write packed blocks into integrity-checked FLUX 2.1.0 binary shards + manifest.json."""
    if blocks_per_shard <= 0:
        raise ValueError("blocks_per_shard must be > 0")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seq_len = blocks[0].seq_len if blocks else 0
    entries: list[ShardEntry] = []
    total_bytes = 0
    total_real_tokens = 0

    for shard_idx, start in enumerate(range(0, len(blocks), blocks_per_shard)):
        chunk = blocks[start : start + blocks_per_shard]
        payload = {
            "format": "shardmill.flux.v1",
            "shard_index": shard_idx,
            "seq_len": seq_len,
            "compressed": compress,
            "blocks": [_encode_block(b, compress) for b in chunk],
        }
        frame = encode(
            payload,
            dictionary=SHARD_DICTIONARY,
            key=hmac_key,
        )
        fname = f"shard-{shard_idx:05d}.flx"
        fpath = out_path / fname
        fpath.write_bytes(frame)
        digest = hashlib.sha256(frame).hexdigest()
        real_toks = sum(b.real_tokens for b in chunk)
        cap = sum(b.seq_len for b in chunk)
        total_bytes += len(frame)
        total_real_tokens += real_toks
        entries.append(
            ShardEntry(
                shard_index=shard_idx,
                filename=fname,
                blocks_count=len(chunk),
                real_tokens=real_toks,
                total_capacity=cap,
                byte_size=len(frame),
                sha256=digest,
            )
        )

    manifest = ShardManifest(
        version="1.0",
        flux_version="2.1.0",
        seq_len=seq_len,
        compressed=compress,
        signed=hmac_key is not None,
        total_shards=len(entries),
        total_blocks=len(blocks),
        total_real_tokens=total_real_tokens,
        total_bytes=total_bytes,
        shards=entries,
    )
    (out_path / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


class ShardReader:
    """Verified, resumable reader for FLUX 2.1.0 shard directories."""

    def __init__(
        self,
        shard_dir: str | os.PathLike[str],
        *,
        hmac_key: bytes | None = None,
        verify_sha256: bool = True,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.hmac_key = hmac_key
        self.verify_sha256 = verify_sha256
        manifest_path = self.shard_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ShardIntegrityError(f"Missing manifest.json in {self.shard_dir}")
        self.manifest = ShardManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if self.manifest.signed and self.hmac_key is None:
            raise ShardIntegrityError("Shards are HMAC-signed; hmac_key is required to read")

    def read_shard(self, shard_index: int) -> list[PackedBlock]:
        if shard_index < 0 or shard_index >= len(self.manifest.shards):
            raise IndexError(f"shard_index {shard_index} out of range")
        entry = self.manifest.shards[shard_index]
        fpath = self.shard_dir / entry.filename
        if not fpath.is_file():
            raise ShardIntegrityError(f"Missing shard file: {fpath}")
        raw = fpath.read_bytes()
        if self.verify_sha256:
            got_sha = hashlib.sha256(raw).hexdigest()
            if got_sha != entry.sha256:
                raise ShardIntegrityError(
                    f"SHA-256 mismatch for {entry.filename}: expected {entry.sha256}, got {got_sha}"
                )
        try:
            payload = decode(raw, dictionary=SHARD_DICTIONARY, key=self.hmac_key)
        except FluxError as exc:
            raise ShardIntegrityError(f"FLUX verification failed for {entry.filename}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("format") != "shardmill.flux.v1":
            raise ShardIntegrityError(f"Unexpected shard payload format in {entry.filename}")

        compressed = bool(payload.get("compressed", False))
        return [_decode_block(item, compressed) for item in payload["blocks"]]

    def iter_blocks(
        self,
        *,
        start_shard: int = 0,
        start_block: int = 0,
    ) -> Iterator[tuple[int, int, PackedBlock]]:
        """Yield (shard_index, block_index_in_shard, PackedBlock) with resumable cursor."""
        for shard_idx in range(start_shard, len(self.manifest.shards)):
            blocks = self.read_shard(shard_idx)
            first_b = start_block if shard_idx == start_shard else 0
            for b_idx in range(first_b, len(blocks)):
                yield shard_idx, b_idx, blocks[b_idx]

    def verify_all(self) -> tuple[bool, int]:
        """Verify every shard's SHA-256, CRC-32, and HMAC (if signed). Returns (ok, total_blocks)."""
        total = 0
        for entry in self.manifest.shards:
            blks = self.read_shard(entry.shard_index)
            total += len(blks)
        return True, total
