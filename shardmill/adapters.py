# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Trainer adapters for PyTorch, Hugging Face TRL, and Axolotl over FLUX 2.1.0 shards.

All adapters preserve document-boundary isolation via per-document resetting position_ids,
labels masked with -100 on padding/boundary positions, cu_seqlens for FlashAttention varlen,
and optional 4D block-diagonal causal attention masks. Works with or without torch/datasets installed.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from .flux_shards import ShardReader
from .packing import PackedBlock, build_block_diagonal_mask


def compute_position_ids(block: PackedBlock) -> list[int]:
    """Compute position_ids that reset to 0 at every packed document boundary."""
    pos = [0] * block.seq_len
    for start, end in block.attention_boundaries:
        for i in range(start, end):
            pos[i] = i - start
    return pos


def block_to_model_inputs(
    block: PackedBlock,
    *,
    ignore_index: int = -100,
    include_4d_mask: bool = False,
    include_cu_seqlens: bool = True,
) -> dict[str, Any]:
    """Convert one PackedBlock into trainer-ready input_ids, labels, position_ids, attention_mask."""
    labels = [
        tok if mask else ignore_index
        for tok, mask in zip(block.tokens, block.loss_mask, strict=True)
    ]
    position_ids = compute_position_ids(block)
    attention_mask: Any = (
        build_block_diagonal_mask(block)
        if include_4d_mask
        else [1 if d >= 0 else 0 for d in block.doc_ids]
    )
    out: dict[str, Any] = {
        "input_ids": list(block.tokens),
        "labels": labels,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    if include_cu_seqlens:
        out["cu_seqlens"] = list(block.cu_seqlens)
    return out


def _maybe_import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _convert_item_tensors(item: dict[str, Any], torch_mod: Any) -> dict[str, Any]:
    if torch_mod is None:
        return item
    out: dict[str, Any] = {
        "input_ids": torch_mod.tensor(item["input_ids"], dtype=torch_mod.long),
        "labels": torch_mod.tensor(item["labels"], dtype=torch_mod.long),
        "attention_mask": torch_mod.tensor(item["attention_mask"], dtype=torch_mod.long),
        "position_ids": torch_mod.tensor(item["position_ids"], dtype=torch_mod.long),
    }
    if "cu_seqlens" in item:
        out["cu_seqlens"] = torch_mod.tensor(item["cu_seqlens"], dtype=torch_mod.int32)
    return out


class ShardmillMapDataset:
    """PyTorch map-style Dataset over a verified FLUX 2.1.0 shard directory."""

    def __init__(
        self,
        shard_dir: str | os.PathLike[str],
        *,
        hmac_key: bytes | None = None,
        ignore_index: int = -100,
        include_4d_mask: bool = False,
        as_tensors: bool = True,
    ) -> None:
        self.reader = ShardReader(shard_dir, hmac_key=hmac_key)
        self.ignore_index = ignore_index
        self.include_4d_mask = include_4d_mask
        self.as_tensors = as_tensors
        self._torch = _maybe_import_torch() if as_tensors else None
        # Build prefix index of (start_block, end_block, shard_index)
        self._offsets: list[tuple[int, int, int]] = []
        cursor = 0
        for s in self.reader.manifest.shards:
            self._offsets.append((cursor, cursor + s.blocks_count, s.shard_index))
            cursor += s.blocks_count
        self._total = cursor
        self._cached_shard_idx: int = -1
        self._cached_blocks: list[PackedBlock] = []

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._total
        if index < 0 or index >= self._total:
            raise IndexError(f"index {index} out of range for dataset of size {self._total}")
        for start, end, shard_idx in self._offsets:
            if start <= index < end:
                if self._cached_shard_idx != shard_idx:
                    self._cached_blocks = self.reader.read_shard(shard_idx)
                    self._cached_shard_idx = shard_idx
                block = self._cached_blocks[index - start]
                item = block_to_model_inputs(
                    block,
                    ignore_index=self.ignore_index,
                    include_4d_mask=self.include_4d_mask,
                )
                return _convert_item_tensors(item, self._torch)
        raise IndexError(index)


def _torch_iterable_base() -> Any:
    """Return torch.utils.data.IterableDataset when torch is installed, else ``object``.

    Recent PyTorch DataLoaders treat any dataset that is not an instance of
    ``torch.utils.data.IterableDataset`` as map-style (requiring ``__len__``), so the
    iterable adapter must inherit from it to support multi-worker loading.
    """
    try:
        from torch.utils.data import IterableDataset  # type: ignore[import-not-found]

        return IterableDataset
    except ImportError:
        return object


class ShardmillIterableDataset(_torch_iterable_base()):  # type: ignore[misc]
    """PyTorch IterableDataset with DataLoader multi-worker & DDP rank shard partitioning."""

    def __init__(
        self,
        shard_dir: str | os.PathLike[str],
        *,
        hmac_key: bytes | None = None,
        ignore_index: int = -100,
        include_4d_mask: bool = False,
        shuffle_shards: bool = False,
        seed: int = 0x5A4D111,
        rank: int = 0,
        world_size: int = 1,
        as_tensors: bool = True,
    ) -> None:
        self.reader = ShardReader(shard_dir, hmac_key=hmac_key)
        self.ignore_index = ignore_index
        self.include_4d_mask = include_4d_mask
        self.shuffle_shards = shuffle_shards
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.as_tensors = as_tensors
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[dict[str, Any]]:
        torch_mod = _maybe_import_torch() if self.as_tensors else None
        shard_ids = [s.shard_index for s in self.reader.manifest.shards]
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(shard_ids)

        # Partition across distributed ranks first
        shard_ids = shard_ids[self.rank :: self.world_size]

        # Partition across PyTorch DataLoader workers if running inside a worker
        if torch_mod is not None:
            worker_info = torch_mod.utils.data.get_worker_info()
            if worker_info is not None and worker_info.num_workers > 1:
                shard_ids = shard_ids[worker_info.id :: worker_info.num_workers]

        for sidx in shard_ids:
            for block in self.reader.read_shard(sidx):
                item = block_to_model_inputs(
                    block,
                    ignore_index=self.ignore_index,
                    include_4d_mask=self.include_4d_mask,
                )
                yield _convert_item_tensors(item, torch_mod)


def shardmill_collate_fn(
    batch: Sequence[dict[str, Any]],
    *,
    as_tensors: bool = True,
) -> dict[str, Any]:
    """Collate a list of shardmill model-input dicts into a training batch."""
    if not batch:
        return {}
    torch_mod = _maybe_import_torch() if as_tensors else None
    keys = ("input_ids", "labels", "attention_mask", "position_ids")
    out: dict[str, Any] = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if torch_mod is not None:
            tensors = [
                v if isinstance(v, torch_mod.Tensor) else torch_mod.tensor(v, dtype=torch_mod.long)
                for v in vals
            ]
            out[k] = torch_mod.stack(tensors, dim=0)
        else:
            out[k] = vals
    if "cu_seqlens" in batch[0]:
        out["cu_seqlens"] = [b["cu_seqlens"] for b in batch]
    return out


class DataCollatorForShardmill:
    """Hugging Face TRL / Transformers DataCollator preserving packed document boundaries."""

    def __init__(self, *, as_tensors: bool = True) -> None:
        self.as_tensors = as_tensors

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return shardmill_collate_fn(features, as_tensors=self.as_tensors)


def to_trl_dataset(
    shard_dir: str | os.PathLike[str],
    *,
    hmac_key: bytes | None = None,
    ignore_index: int = -100,
    include_4d_mask: bool = False,
) -> Any:
    """Load FLUX shards as a Hugging Face TRL SFTTrainer-ready Dataset (packing=False).

    Returns a datasets.Dataset if Hugging Face datasets is installed, otherwise a list of dicts.
    """
    reader = ShardReader(shard_dir, hmac_key=hmac_key)
    records = [
        block_to_model_inputs(
            b,
            ignore_index=ignore_index,
            include_4d_mask=include_4d_mask,
            include_cu_seqlens=False,
        )
        for _, _, b in reader.iter_blocks()
    ]
    try:
        from datasets import Dataset  # type: ignore[import-not-found]

        return Dataset.from_list(records)
    except ImportError:
        return records


def export_axolotl_dataset(
    shard_dir: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    fmt: str = "jsonl",
    hmac_key: bytes | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Export pre-packed FLUX shards to an Axolotl pretokenized dataset + YAML config dict.

    Supports fmt='jsonl' (zero-dependency) and fmt='parquet' (requires pyarrow).
    """
    reader = ShardReader(shard_dir, hmac_key=hmac_key)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    records = [
        block_to_model_inputs(b, ignore_index=ignore_index, include_cu_seqlens=False)
        for _, _, b in reader.iter_blocks()
    ]

    resolved_fmt = fmt.lower()
    if resolved_fmt == "parquet":
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Parquet export requires pyarrow: pip install 'shardmill[parquet]'") from exc
        table = pa.Table.from_pylist(records)
        pq.write_table(table, out_p)
    elif resolved_fmt == "jsonl":
        with out_p.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
    else:
        raise ValueError(f"Unsupported Axolotl export format: {fmt!r} (expected 'jsonl' or 'parquet')")

    axolotl_config = {
        "sequence_len": reader.manifest.seq_len,
        "sample_packing": False,  # already pre-packed by shardmill with boundary isolation
        "datasets": [
            {
                "path": str(out_p),
                # Axolotl passes ds_type to datasets.load_dataset as the builder
                # name; JSON Lines files use the "json" builder.
                "type": "pretokenized",
                "ds_type": "json" if resolved_fmt == "jsonl" else "parquet",
            }
        ],
    }
    return {
        "output_path": str(out_p),
        "format": resolved_fmt,
        "num_blocks": len(records),
        "seq_len": reader.manifest.seq_len,
        "axolotl_config": axolotl_config,
    }
