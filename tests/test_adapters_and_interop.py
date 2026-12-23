# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Tests for Stage 4: Trainer adapters (PyTorch, TRL, Axolotl), Python<->Rust BPE parity,
Python<->Rust FLUX 2.1.0 shard interop, and 4th SCRAWL gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from shardmill import policy
from shardmill.adapters import (
    DataCollatorForShardmill,
    ShardmillIterableDataset,
    ShardmillMapDataset,
    block_to_model_inputs,
    compute_position_ids,
    export_axolotl_dataset,
    shardmill_collate_fn,
    to_trl_dataset,
)
from shardmill.flux_shards import ShardReader, write_flux_shards
from shardmill.packing import pack_sequences
from shardmill.tokenizer import BPETokenizer

RUST_BIN = Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "shardmill-rs"


def test_trainer_adapters_pytorch_trl_axolotl(tmp_path: Path) -> None:
    tok = BPETokenizer.builtin()
    docs = [
        f"Training example {i}: deterministic sequence packing isolates document boundaries cleanly."
        for i in range(12)
    ]
    seqs = [tok.encode(d, add_eos=True) for d in docs]
    packed = pack_sequences(seqs, seq_len=64, strategy="obfd")
    shard_dir = tmp_path / "shards"
    write_flux_shards(packed.blocks, shard_dir, blocks_per_shard=2, compress=True)

    # position_ids reset at each document boundary
    b0 = packed.blocks[0]
    pos = compute_position_ids(b0)
    assert len(pos) == 64
    for start, end in b0.attention_boundaries:
        assert pos[start:end] == list(range(end - start))

    item0 = block_to_model_inputs(b0, include_4d_mask=True)
    assert len(item0["attention_mask"]) == 64
    assert len(item0["attention_mask"][0]) == 64

    # PyTorch Map & Iterable datasets (as_tensors=False works without torch installed)
    map_ds = ShardmillMapDataset(shard_dir, as_tensors=False)
    assert len(map_ds) == len(packed.blocks)
    first = map_ds[0]
    assert first["input_ids"] == b0.tokens
    assert map_ds[-1]["input_ids"] == packed.blocks[-1].tokens

    iter_ds = ShardmillIterableDataset(shard_dir, shuffle_shards=True, seed=7, as_tensors=False)
    iter_ds.set_epoch(1)
    streamed = list(iter_ds)
    assert len(streamed) == len(packed.blocks)

    # DDP rank partitioning covers all blocks without overlap
    r0 = list(ShardmillIterableDataset(shard_dir, rank=0, world_size=2, as_tensors=False))
    r1 = list(ShardmillIterableDataset(shard_dir, rank=1, world_size=2, as_tensors=False))
    assert len(r0) + len(r1) == len(packed.blocks)

    batch = shardmill_collate_fn([map_ds[0], map_ds[1]], as_tensors=False)
    assert len(batch["input_ids"]) == 2
    assert len(batch["cu_seqlens"]) == 2

    # TRL adapter
    trl_ds = to_trl_dataset(shard_dir)
    assert len(trl_ds) == len(packed.blocks)
    collator = DataCollatorForShardmill(as_tensors=False)
    trl_batch = collator([trl_ds[0], trl_ds[1]])
    assert len(trl_batch["labels"]) == 2

    # Axolotl export
    axo_out = tmp_path / "axolotl_pretokenized.jsonl"
    axo_info = export_axolotl_dataset(shard_dir, axo_out, fmt="jsonl")
    assert axo_info["num_blocks"] == len(packed.blocks)
    assert axo_info["axolotl_config"]["sample_packing"] is False
    lines = axo_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(packed.blocks)
    parsed = json.loads(lines[0])
    assert parsed["input_ids"] == b0.tokens


def test_python_rust_bpe_token_id_parity(tmp_path: Path) -> None:
    assert RUST_BIN.is_file(), f"Build release binary first: {RUST_BIN}"
    tok = BPETokenizer.builtin()
    samples = [
        "Deterministic sequence packing for the data model! Isn't it 100% real?",
        "Hello <|endoftext|> world <|pad|> café 12345",
        "We're packing 42 shards with zero waste and strict boundaries.",
    ]
    for text in samples:
        py_ids = tok.encode(text, add_eos=True)
        proc = subprocess.run(
            [str(RUST_BIN), "tokenize", text, "--tokenizer", "builtin-bpe", "--add-eos"],
            capture_output=True,
            text=True,
            check=True,
        )
        rs_ids = json.loads(proc.stdout)["ids"]
        assert rs_ids == py_ids, f"Token ID mismatch for {text!r}: py={py_ids} rs={rs_ids}"

    # Trained HF tokenizer.json parity
    trained = BPETokenizer.train(samples * 4, vocab_size=300)
    tj = tmp_path / "tokenizer.json"
    trained.to_hf_json(tj)
    for text in samples:
        py_ids = trained.encode(text, add_eos=False)
        proc = subprocess.run(
            [str(RUST_BIN), "tokenize", text, "--tokenizer", str(tj)],
            capture_output=True,
            text=True,
            check=True,
        )
        rs_ids = json.loads(proc.stdout)["ids"]
        assert rs_ids == py_ids


def test_python_rust_flux_shard_interop(tmp_path: Path) -> None:
    assert RUST_BIN.is_file(), f"Build release binary first: {RUST_BIN}"
    tok = BPETokenizer.builtin()
    docs = [
        f"Cross-language FLUX shard test document number {i} with deterministic BPE tokens."
        for i in range(10)
    ]
    key = b"shared-interop-hmac-key"

    # 1. Python writes compressed + HMAC-signed FLUX shards -> Rust verifies & reads them
    seqs = [tok.encode(d, add_eos=True) for d in docs]
    packed = pack_sequences(seqs, seq_len=64, strategy="obfd")
    py_dir = tmp_path / "py_shards"
    write_flux_shards(packed.blocks, py_dir, blocks_per_shard=2, compress=True, hmac_key=key)

    proc = subprocess.run(
        [str(RUST_BIN), "flux-read", str(py_dir), "--hmac-key", key.decode()],
        capture_output=True,
        text=True,
        check=True,
    )
    rs_info = json.loads(proc.stdout)
    assert rs_info["total_blocks"] == len(packed.blocks)
    assert rs_info["total_real_tokens"] == sum(b.real_tokens for b in packed.blocks)
    assert rs_info["first_block_tokens_prefix"] == packed.blocks[0].tokens[:16]

    # 2. Rust writes compressed + HMAC-signed FLUX shards -> Python verifies & reads them
    inp = tmp_path / "docs.jsonl"
    inp.write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
    rs_dir = tmp_path / "rs_shards"
    subprocess.run(
        [
            str(RUST_BIN),
            "flux-write",
            str(inp),
            str(rs_dir),
            "--seq-len",
            "64",
            "--strategy",
            "obfd",
            "--blocks-per-shard",
            "2",
            "--hmac-key",
            key.decode(),
            "--tokenizer",
            "builtin-bpe",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    py_reader = ShardReader(rs_dir, hmac_key=key, verify_sha256=True)
    py_blocks = [b for _, _, b in py_reader.iter_blocks()]
    assert len(py_blocks) == len(packed.blocks)
    assert [b.tokens for b in py_blocks] == [b.tokens for b in packed.blocks]


def test_admission_v2_gate_python() -> None:
    assert policy.admission_v2_gate(1, 1, 0, 2) == (policy.ADMIT_DROP, policy.ROUTE_EVAL_QUARANTINE)
    assert policy.admission_v2_gate(1, 0, 0, 2) == (policy.ADMIT_KEEP_PRIORITY, policy.ROUTE_TRAIN_MAIN)
    assert policy.admission_v2_gate(1, 0, 0, 1) == (policy.ADMIT_KEEP_NORMAL, policy.ROUTE_TRAIN_MAIN)
    assert policy.admission_v2_gate(0, 0, 0, 2) == (policy.ADMIT_DROP, policy.ROUTE_REJECT)
    assert policy.admission_v2_gate(1, 0, 1, 2) == (policy.ADMIT_DROP, policy.ROUTE_REJECT)


def _build_adapter_shards(tmp_path: Path) -> tuple[Path, int]:
    tok = BPETokenizer.builtin()
    docs = [
        f"Adapter integration document {i}: packed blocks keep document boundaries isolated "
        f"and mask padding positions out of the training loss."
        for i in range(40)
    ]
    seqs = [tok.encode(d, add_eos=True) for d in docs]
    packed = pack_sequences(seqs, seq_len=64, strategy="obfd")
    shard_dir = tmp_path / "adapter_shards"
    write_flux_shards(packed.blocks, shard_dir, blocks_per_shard=4, compress=True)
    return shard_dir, len(packed.blocks)


def test_pytorch_adapters_with_real_torch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    shard_dir, n_blocks = _build_adapter_shards(tmp_path)
    ds = ShardmillMapDataset(shard_dir)
    assert len(ds) == n_blocks
    item = ds[0]
    for key in ("input_ids", "labels", "attention_mask", "position_ids"):
        assert isinstance(item[key], torch.Tensor)
        assert item[key].dtype == torch.long
        assert tuple(item[key].shape) == (64,)
    assert isinstance(item["cu_seqlens"], torch.Tensor)

    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=shardmill_collate_fn)
    batch = next(iter(loader))
    assert tuple(batch["input_ids"].shape) == (8, 64)
    assert tuple(batch["labels"].shape) == (8, 64)
    # Padded positions are ignored by the loss.
    pad_positions = batch["attention_mask"] == 0
    assert bool((batch["labels"][pad_positions] == -100).all())

    # Iterable adapter must behave as a torch IterableDataset, including with workers.
    assert isinstance(ShardmillIterableDataset(shard_dir), torch.utils.data.IterableDataset)
    total = 0
    for b in DataLoader(
        ShardmillIterableDataset(shard_dir), batch_size=8, num_workers=2, collate_fn=shardmill_collate_fn
    ):
        total += int(b["input_ids"].shape[0])
    assert total == n_blocks

    # One real optimization step on a tiny causal LM.
    model = torch.nn.Embedding(int(batch["input_ids"].max()) + 1, 16)
    head = torch.nn.Linear(16, model.num_embeddings)
    logits = head(model(batch["input_ids"]))
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), batch["labels"][:, 1:].reshape(-1), ignore_index=-100
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_trl_dataset_and_collator_with_real_datasets(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    torch = pytest.importorskip("torch")
    shard_dir, n_blocks = _build_adapter_shards(tmp_path)
    ds = to_trl_dataset(shard_dir)
    assert isinstance(ds, datasets.Dataset)
    assert len(ds) == n_blocks
    assert set(ds.column_names) == {"input_ids", "labels", "attention_mask", "position_ids"}
    batch = DataCollatorForShardmill()([ds[0], ds[1]])
    assert tuple(batch["input_ids"].shape) == (2, 64)
    assert isinstance(batch["position_ids"], torch.Tensor)


def test_axolotl_export_config_uses_loadable_builders(tmp_path: Path) -> None:
    shard_dir, n_blocks = _build_adapter_shards(tmp_path)
    info = export_axolotl_dataset(shard_dir, tmp_path / "axo.jsonl", fmt="jsonl")
    entry = info["axolotl_config"]["datasets"][0]
    # Axolotl passes ds_type to datasets.load_dataset; JSON Lines uses the "json" builder.
    assert entry["ds_type"] == "json"
    rows = [json.loads(line) for line in (tmp_path / "axo.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == n_blocks
    assert {"input_ids", "labels", "attention_mask"} <= set(rows[0])
    pytest.importorskip("pyarrow")
    pq_info = export_axolotl_dataset(shard_dir, tmp_path / "axo.parquet", fmt="parquet")
    assert pq_info["axolotl_config"]["datasets"][0]["ds_type"] == "parquet"
