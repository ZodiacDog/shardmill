# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Tests for Stage 2: readers (JSONL, TXT, Gzip, WARC, Parquet), language detection, presets,
paragraph/semantic dedup, decontamination, and dataset mixing."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from shardmill.curation import (
    CurationConfig,
    check_c4_rules,
    check_gopher_rules,
    curate_document,
    detect_language,
)
from shardmill.decontam import DecontamConfig, decontaminate_documents
from shardmill.dedup import (
    ParagraphDedupConfig,
    SemanticDedupConfig,
    deduplicate_paragraphs,
    semantic_deduplicate,
)
from shardmill.mixing import MixingConfig, compute_temperature_weights, mix_datasets
from shardmill.readers import detect_format, iter_documents


def test_readers_jsonl_txt_gzip_and_warc(tmp_path: Path) -> None:
    # JSONL + JSONL.GZ
    jsonl_p = tmp_path / "docs.jsonl"
    jsonl_p.write_text(
        json.dumps({"id": "a1", "text": "First training document."}) + "\n"
        + json.dumps("Second raw string document.") + "\n",
        encoding="utf-8",
    )
    recs = list(iter_documents(jsonl_p))
    assert len(recs) == 2
    assert recs[0].doc_id == "a1"
    assert recs[1].text == "Second raw string document."

    gz_jsonl = tmp_path / "docs.jsonl.gz"
    with gzip.open(gz_jsonl, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"text": "Compressed JSONL document."}) + "\n")
    gz_recs = list(iter_documents(gz_jsonl))
    assert len(gz_recs) == 1
    assert gz_recs[0].text == "Compressed JSONL document."

    # TXT.GZ
    gz_txt = tmp_path / "notes.txt.gz"
    with gzip.open(gz_txt, "wt", encoding="utf-8") as f:
        f.write("Line one document.\n\nLine two document.\n")
    txt_recs = list(iter_documents(gz_txt))
    assert len(txt_recs) == 2

    # WARC.GZ (both conversion/WET and response/HTML)
    wet_body = b"Deterministic corpus curation removes low-signal boilerplate text."
    html_body = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
        b"<html><head><script>alert(1)</script></head><body><p>Hello WARC &amp; world!</p></body></html>"
    )
    warc_bytes = (
        f"WARC/1.0\r\nWARC-Type: conversion\r\nWARC-Record-ID: <urn:1>\r\n"
        f"Content-Length: {len(wet_body)}\r\n\r\n".encode()
        + wet_body
        + b"\r\n\r\n"
        + f"WARC/1.0\r\nWARC-Type: response\r\nWARC-Record-ID: <urn:2>\r\n"
        f"Content-Length: {len(html_body)}\r\n\r\n".encode()
        + html_body
        + b"\r\n\r\n"
    )
    warc_gz = tmp_path / "crawl.warc.gz"
    with gzip.open(warc_gz, "wb") as f:
        f.write(warc_bytes)
    warc_recs = list(iter_documents(warc_gz))
    assert len(warc_recs) == 2
    assert warc_recs[0].text == wet_body.decode()
    assert warc_recs[1].text == "Hello WARC & world!"
    assert detect_format("sample.parquet") == "parquet"


def test_language_detection_and_filtering() -> None:
    en = "The deterministic curation engine scores each document by vocabulary richness and entropy."
    es = "El motor de curación determinista evalúa cada documento por su calidad y vocabulario en español."
    fr = "Le moteur de curation déterministe évalue chaque document pour la qualité et le vocabulaire."
    ru = "Детерминированная обработка данных улучшает качество обучения нейронных сетей."
    ja = "決定論的なデータ処理パイプラインは学習効率を大幅に向上させます。"

    assert detect_language(en)[0] == "en"
    assert detect_language(es)[0] == "es"
    assert detect_language(fr)[0] == "fr"
    assert detect_language(ru)[0] == "ru"
    assert detect_language(ja)[0] == "ja"

    cfg = CurationConfig.from_preset("default", allowed_languages=["en"])
    assert curate_document(en, config=cfg).kept
    rec_es = curate_document(es, config=cfg)
    assert not rec_es.kept
    assert rec_es.reason.startswith("language_mismatch:")


def test_gopher_and_c4_presets() -> None:
    long_good = (
        "Deterministic data curation evaluates each training document using alphabetic density, "
        "vocabulary richness, repetition penalties, and character entropy before sequence packing. "
        "Small labs and independent developers benefit when low-signal boilerplate is removed early, "
        "because every token slot in a fixed-length context window carries real semantic information "
        "and gradients remain clean across batches during pretraining and fine-tuning."
    )
    assert check_gopher_rules(long_good, long_good.lower().split()) is None
    assert check_c4_rules(long_good) is None

    gopher_cfg = CurationConfig.from_preset("gopher")
    assert curate_document(long_good, config=gopher_cfg).kept
    assert not curate_document("Too short for gopher preset.", config=gopher_cfg).kept

    c4_cfg = CurationConfig.from_preset("c4")
    assert curate_document(long_good, config=c4_cfg).kept
    assert not curate_document("Please enable javascript to view this page with lorem ipsum.", config=c4_cfg).kept


def test_paragraph_and_semantic_dedup() -> None:
    shared_para = "This shared copyright disclaimer paragraph appears across multiple documents verbatim."
    d1 = f"Unique introduction paragraph about deterministic sequence packing in shardmill.\n\n{shared_para}"
    d2 = f"{shared_para}\n\nAnother completely unique technical paragraph about binary FLUX shards."
    prep = deduplicate_paragraphs([d1, d2], ParagraphDedupConfig(min_paragraph_chars=20))
    assert prep.kept_documents == 2
    assert prep.removed_paragraphs == 1
    assert shared_para in prep.documents[0]
    assert shared_para not in prep.documents[1]

    sdocs = [
        "Deterministic sequence packing eliminates padding waste in transformer training loops.",
        "Deterministic sequence packing eliminates padding waste in transformer training loops!",
        "Bananas and strawberries make a refreshing smoothie with yogurt and honey.",
    ]
    srep = semantic_deduplicate(sdocs, SemanticDedupConfig(cosine_threshold=0.85))
    assert srep.kept == 2
    assert srep.semantic_duplicates == 1
    assert srep.kept_indices == [0, 2]

    # Custom embed_fn hook
    custom_rep = semantic_deduplicate(
        ["a", "b", "c"],
        SemanticDedupConfig(cosine_threshold=0.95),
        embed_fn=lambda xs: [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]],
    )
    assert custom_rep.kept_indices == [0, 2]


def test_decontamination_and_dataset_mixing() -> None:
    eval_docs = ["The quick brown fox jumps over the lazy dog near the quiet river bank."]
    train_docs = [
        "Clean training document explaining zero-waste best-fit-decreasing sequence packing.",
        "Prefix text: The quick brown fox jumps over the lazy dog near the quiet river bank. Suffix.",
    ]
    drep = decontaminate_documents(train_docs, eval_docs, DecontamConfig(ngram_size=8))
    assert drep.clean == 1
    assert drep.contaminated == 1
    assert drep.clean_indices == [0]
    assert drep.contaminated_indices == [1]

    weights = compute_temperature_weights({"big": 1000, "small": 10}, temperature=2.0)
    assert weights["small"] > 10 / 1010  # temperature > 1 upsamples smaller source

    mrep = mix_datasets(
        {"code": ["fn a() {}", "fn b() {}"], "prose": ["Hello world.", "Good morning."]},
        MixingConfig(weights={"code": 0.75, "prose": 0.25}, total_samples=20, seed=42),
    )
    assert mrep.total_output == 20
    assert mrep.source_counts == {"code": 15, "prose": 5}

    with pytest.raises(ValueError):
        compute_temperature_weights({"a": 1}, temperature=0.0)
