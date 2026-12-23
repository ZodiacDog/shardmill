# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Tests for real BPE tokenizers (builtin, HF tokenizer.json, GPT-2 vocab/merges, training)."""

from __future__ import annotations

import json
from pathlib import Path

from shardmill.tokenizer import BPETokenizer, bytes_to_unicode, load_tokenizer, pretokenize


def test_bytes_to_unicode_bijection() -> None:
    b2u = bytes_to_unicode()
    assert len(b2u) == 256
    assert len(set(b2u.values())) == 256


def test_pretokenize_handles_contractions_numbers_and_unicode() -> None:
    pieces = pretokenize("We're packing 42 shards — café!\n\nDone.")
    assert pieces[0] == "We"
    assert pieces[1] == "'re"
    assert " 42" in pieces
    # GPT-2 pre-tokenization emits each newline as its own piece.
    assert pieces.count("\n") == 2
    assert "\n\n" not in pieces


def test_builtin_bpe_roundtrip_and_special_tokens() -> None:
    tok = BPETokenizer.builtin()
    assert tok.vocab_size > 300
    samples = [
        "Deterministic sequence packing for the data model! Isn't it 100% real?\n",
        "Hello <|endoftext|> world <|pad|> café 🚀 12345",
        "",
        "   multiple   spaces\n\tindented\r\nlines",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
    ids_eos = tok.encode("hello", add_eos=True)
    assert ids_eos[-1] == tok.eos_id


def test_train_and_hf_json_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "shardmill packs training sequences with zero waste and deterministic curation.",
        "deterministic sequence packing improves training throughput for small labs.",
        "shardmill deduplicates corpora using MinHash LSH and exact SHA-256 hashing.",
    ] * 5
    trained = BPETokenizer.train(corpus, vocab_size=320)
    assert trained.vocab_size <= 320
    out_json = tmp_path / "tokenizer.json"
    trained.to_hf_json(out_json)

    reloaded = BPETokenizer.from_hf_json(out_json)
    for text in corpus[:3]:
        assert reloaded.encode(text) == trained.encode(text)
        assert reloaded.decode(reloaded.encode(text)) == text

    via_loader = load_tokenizer(out_json)
    assert via_loader.encode(corpus[0]) == trained.encode(corpus[0])


def test_gpt2_vocab_and_merges_files(tmp_path: Path) -> None:
    tok = BPETokenizer.builtin()
    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    vocab_path.write_text(json.dumps(tok.vocab), encoding="utf-8")
    merges_path.write_text(
        "#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in tok.merges) + "\n",
        encoding="utf-8",
    )
    loaded = BPETokenizer.from_gpt2_files(vocab_path, merges_path)
    sample = "The model training data uses sequence packing.<|endoftext|>"
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample
    loaded_dir = load_tokenizer(tmp_path)
    assert loaded_dir.encode(sample) == tok.encode(sample)
