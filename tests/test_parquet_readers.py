# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Real Parquet reading tests for the Python reader and the native Rust reader."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from shardmill.readers import detect_format, iter_documents

RUST_BIN = Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "shardmill-rs"

TEXTS = [
    f"Document {i}: deterministic curation, deduplication, and packing for small labs, café 日本語."
    for i in range(1200)
] + [None, "tail document with enough characters to be kept by curation defaults"]


def _write_parquet(path: Path, **kwargs: object) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    ids = [f"id-{i}" for i in range(len(TEXTS))]
    table = pa.table({"id": ids, "text": TEXTS, "n": list(range(len(TEXTS)))})
    pq.write_table(table, path, row_group_size=250, **kwargs)


def _rust_texts(path: Path) -> list[str]:
    assert RUST_BIN.is_file(), f"Build release binary first: {RUST_BIN}"
    out = path.parent / (path.name + ".curated.jsonl")
    subprocess.run(
        [str(RUST_BIN), "curate", str(path), "-o", str(out), "--min-chars", "0"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return [json.loads(line)["text"] for line in out.read_text(encoding="utf-8").splitlines() if line]


VARIANTS = [
    {"compression": "snappy"},
    {"compression": "gzip"},
    {"compression": "none"},
    {"compression": "zstd"},
    {"compression": "brotli"},
    {"compression": "lz4"},
    {"compression": "snappy", "use_dictionary": False},
    {"compression": "snappy", "data_page_version": "2.0"},
    {"compression": "snappy", "data_page_version": "1.0"},
    {"compression": "snappy", "use_dictionary": False, "column_encoding": {"text": "DELTA_BYTE_ARRAY"}},
    {
        "compression": "gzip",
        "use_dictionary": False,
        "column_encoding": {"text": "DELTA_LENGTH_BYTE_ARRAY"},
    },
]


def test_detect_parquet_format() -> None:
    assert detect_format("corpus.parquet") == "parquet"
    assert detect_format("corpus.pq") == "parquet"


TEXT_ONLY_VARIANTS = VARIANTS[9:]
VARIANTS = VARIANTS[:9]


def _check_variant(tmp_path: Path, kwargs: dict[str, object]) -> None:
    path = tmp_path / "docs.parquet"
    _write_parquet(path, **kwargs)
    expected = [t for t in TEXTS if t is not None]
    py_records = list(iter_documents(path))
    assert [r.text for r in py_records] == expected
    assert py_records[0].doc_id == "id-0"
    # The null text row (index 1200) is skipped, but row numbering continues.
    assert py_records[-1].doc_id == f"id-{len(TEXTS) - 1}"
    assert _rust_texts(path) == expected


def test_python_and_rust_read_parquet_snappy(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[0])


def test_python_and_rust_read_parquet_gzip(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[1])


def test_python_and_rust_read_parquet_uncompressed(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[2])


def test_python_and_rust_read_parquet_zstd(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[3])


def test_python_and_rust_read_parquet_brotli(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[4])


def test_python_and_rust_read_parquet_lz4(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[5])


def test_python_and_rust_read_parquet_plain_encoding(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[6])


def test_python_and_rust_read_parquet_data_page_v2(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[7])


def test_python_and_rust_read_parquet_data_page_v1(tmp_path: Path) -> None:
    _check_variant(tmp_path, VARIANTS[8])


def test_python_and_rust_read_parquet_delta_byte_array(tmp_path: Path) -> None:
    _check_variant(tmp_path, TEXT_ONLY_VARIANTS[0])


def test_python_and_rust_read_parquet_delta_length_byte_array(tmp_path: Path) -> None:
    _check_variant(tmp_path, TEXT_ONLY_VARIANTS[1])


def test_parquet_fallback_text_column_and_integer_ids(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "fallback.parquet"
    pq.write_table(
        pa.table({"id": pa.array([10, 11, 12], type=pa.int64()), "content": ["alpha text", None, "gamma text"]}),
        path,
    )
    recs = list(iter_documents(path))
    assert [(r.doc_id, r.text) for r in recs] == [("10", "alpha text"), ("12", "gamma text")]
    assert _rust_texts(path) == ["alpha text", "gamma text"]


def test_rust_parquet_rejects_non_parquet_file(tmp_path: Path) -> None:
    path = tmp_path / "fake.parquet"
    path.write_bytes(b"not a parquet file at all")
    proc = subprocess.run(
        [str(RUST_BIN), "curate", str(path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode != 0
    assert "Parquet" in proc.stderr
