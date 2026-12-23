# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Streaming input readers for JSONL, plain text, Gzip, Common Crawl WARC, and Parquet."""

from __future__ import annotations

import gzip
import html
import io
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

SUPPORTED_EXTENSIONS = (
    ".jsonl.gz",
    ".txt.gz",
    ".warc.gz",
    ".wet.gz",
    ".jsonl",
    ".txt",
    ".warc",
    ".wet",
    ".parquet",
    ".gz",
)


@dataclass(frozen=True)
class DocumentRecord:
    """One streamed document record from an input file."""

    text: str
    doc_id: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_format(path: str | os.PathLike[str]) -> str:
    """Infer input format ('jsonl', 'txt', 'warc', 'parquet') from filename."""
    name = Path(path).name.lower()
    name = name.removesuffix(".gz")
    if name.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if name.endswith((".warc", ".wet")):
        return "warc"
    if name.endswith((".parquet", ".pq")):
        return "parquet"
    return "txt"


def _strip_html(raw: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _WS_RE.sub(" ", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return _BLANK_LINES_RE.sub("\n\n", text).strip()


def _iter_jsonl_stream(
    stream: io.TextIOBase,
    *,
    source: str,
    text_field: str = "text",
    id_field: str = "id",
) -> Iterator[DocumentRecord]:
    for idx, line in enumerate(stream):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if isinstance(obj, str):
            yield DocumentRecord(text=obj, doc_id=f"{source}:{idx}", source=source)
        elif isinstance(obj, dict):
            text = obj.get(text_field)
            if text is None:
                for fallback in ("text", "content", "document", "body"):
                    if fallback in obj and isinstance(obj[fallback], str):
                        text = obj[fallback]
                        break
            if not isinstance(text, str):
                raise TypeError(f"{source}:{idx}: JSON object missing string field {text_field!r}")
            doc_id = obj.get(id_field)
            meta = {k: v for k, v in obj.items() if k not in (text_field, id_field)}
            yield DocumentRecord(
                text=text,
                doc_id=str(doc_id) if doc_id is not None else f"{source}:{idx}",
                source=source,
                metadata=meta,
            )
        else:
            raise TypeError(f"{source}:{idx}: JSONL line must be a JSON object or string")


def _iter_txt_stream(
    stream: io.TextIOBase,
    *,
    source: str,
    txt_mode: str = "lines",
) -> Iterator[DocumentRecord]:
    if txt_mode == "paragraphs":
        buf: list[str] = []
        idx = 0
        for line in stream:
            if line.strip():
                buf.append(line.rstrip("\r\n"))
            elif buf:
                yield DocumentRecord(text="\n".join(buf), doc_id=f"{source}:{idx}", source=source)
                buf.clear()
                idx += 1
        if buf:
            yield DocumentRecord(text="\n".join(buf), doc_id=f"{source}:{idx}", source=source)
    else:
        for idx, line in enumerate(stream):
            s = line.strip()
            if s:
                yield DocumentRecord(text=s, doc_id=f"{source}:{idx}", source=source)


def iter_warc_stream(
    stream: BinaryIO,
    *,
    source: str = "<warc>",
    strip_html_responses: bool = True,
) -> Iterator[DocumentRecord]:
    """Stream Common Crawl WARC/1.0, WARC/1.1, and WET conversion records."""
    idx = 0
    while True:
        # Scan for WARC/ header line
        line = stream.readline()
        if not line:
            break
        while line and not line.startswith(b"WARC/"):
            line = stream.readline()
        if not line:
            break

        headers: dict[str, str] = {}
        while True:
            hline = stream.readline()
            if not hline or hline in (b"\r\n", b"\n"):
                break
            decoded = hline.decode("utf-8", errors="replace").strip()
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_length = int(headers.get("content-length", "0"))
        payload = stream.read(content_length) if content_length > 0 else b""
        warc_type = headers.get("warc-type", "").lower()
        uri = headers.get("warc-target-uri", "")
        rec_id = headers.get("warc-record-id", f"{source}:{idx}")

        if warc_type == "conversion":
            text = payload.decode("utf-8", errors="replace").strip()
            if text:
                yield DocumentRecord(
                    text=text,
                    doc_id=rec_id,
                    source=source,
                    metadata={"warc_type": warc_type, "uri": uri},
                )
                idx += 1
        elif warc_type == "response":
            # Split HTTP header from HTTP body
            sep = b"\r\n\r\n"
            pos = payload.find(sep)
            if pos == -1:
                sep = b"\n\n"
                pos = payload.find(sep)
            if pos != -1:
                http_head = payload[:pos].decode("iso-8859-1", errors="replace").lower()
                body = payload[pos + len(sep) :]
                # Only extract text/* or HTML responses
                is_text = ("content-type: text/" in http_head) or ("content-type:" not in http_head)
                if is_text:
                    raw_text = body.decode("utf-8", errors="replace")
                    text = _strip_html(raw_text) if strip_html_responses else raw_text.strip()
                    if text:
                        yield DocumentRecord(
                            text=text,
                            doc_id=rec_id,
                            source=source,
                            metadata={"warc_type": warc_type, "uri": uri},
                        )
                        idx += 1


def _iter_parquet(
    path: Path,
    *,
    text_field: str = "text",
    id_field: str = "id",
) -> Iterator[DocumentRecord]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading Parquet files requires pyarrow. Install with: pip install 'shardmill[parquet]'"
        ) from exc

    pf = pq.ParquetFile(path)
    schema_names = set(pf.schema_arrow.names)
    col = text_field
    if col not in schema_names:
        for fallback in ("text", "content", "document", "body"):
            if fallback in schema_names:
                col = fallback
                break
        else:
            raise ValueError(
                f"{path}: column {text_field!r} not found (available: {sorted(schema_names)})"
            )
    cols = [col] + ([id_field] if id_field in schema_names and id_field != col else [])
    source = str(path)
    row_idx = 0
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=cols)
        texts = table.column(col).to_pylist()
        ids = table.column(id_field).to_pylist() if id_field in cols and id_field != col else None
        for i, text in enumerate(texts):
            if text is None:
                row_idx += 1
                continue
            doc_id = str(ids[i]) if ids is not None and ids[i] is not None else f"{source}:{row_idx}"
            yield DocumentRecord(text=str(text), doc_id=doc_id, source=source)
            row_idx += 1


def iter_documents(
    path: str | os.PathLike[str],
    *,
    fmt: str = "auto",
    text_field: str = "text",
    id_field: str = "id",
    txt_mode: str = "lines",
) -> Iterator[DocumentRecord]:
    """Lazily stream DocumentRecords from a file or directory (JSONL, TXT, Gzip, WARC, Parquet)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(
            f
            for f in p.rglob("*")
            if f.is_file() and any(f.name.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS)
        )
        for f in files:
            yield from iter_documents(
                f, fmt=fmt, text_field=text_field, id_field=id_field, txt_mode=txt_mode
            )
        return

    resolved_fmt = detect_format(p) if fmt == "auto" else fmt.lower()
    is_gz = p.name.lower().endswith(".gz")
    source = str(p)

    if resolved_fmt == "parquet":
        yield from _iter_parquet(p, text_field=text_field, id_field=id_field)
        return

    if resolved_fmt == "warc":
        if is_gz:
            with gzip.open(p, "rb") as gz_bin:
                yield from iter_warc_stream(gz_bin, source=source)  # type: ignore[arg-type]
        else:
            with p.open("rb") as bin_f:
                yield from iter_warc_stream(bin_f, source=source)
        return

    if is_gz:
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as gz_txt:
            if resolved_fmt == "jsonl":
                yield from _iter_jsonl_stream(gz_txt, source=source, text_field=text_field, id_field=id_field)
            else:
                yield from _iter_txt_stream(gz_txt, source=source, txt_mode=txt_mode)
    else:
        with p.open("r", encoding="utf-8", errors="replace") as txt_f:
            if resolved_fmt == "jsonl":
                yield from _iter_jsonl_stream(txt_f, source=source, text_field=text_field, id_field=id_field)
            else:
                yield from _iter_txt_stream(txt_f, source=source, txt_mode=txt_mode)
