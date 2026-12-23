# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Document curation: quality scoring, boilerplate trimming, email/IPv4 hygiene scrubbing,
edge cases, and Python vs Rust (shardmill-rs curate) parity."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest
from _tools import shardmill_console_script

from shardmill import policy
from shardmill.curation import (
    CurationConfig,
    curate_corpus,
    curate_document,
    score_document,
    scrub_hygiene_text,
    shannon_entropy_bits,
    trim_boilerplate_lines,
)

ROOT = Path(__file__).resolve().parents[1]
RUST_BIN = ROOT / "rust" / "target" / "release" / "shardmill-rs"

GOOD = (
    "Deterministic curation scores each document by alphabetic density, vocabulary richness, "
    "repetition, and character entropy before the policy gate decides whether it belongs in the "
    "training corpus. Careful filtering improves downstream model quality."
)
OTHER_GOOD = (
    "Sequence packing places several documents into one fixed length block while keeping "
    "attention strictly inside each document so nothing leaks across boundaries at all."
)


@pytest.fixture(scope="module")
def rust_bin() -> str:
    if not RUST_BIN.is_file():
        cargo = shutil.which("cargo")
        if cargo is None:
            pytest.fail("shardmill-rs missing and cargo unavailable")
        subprocess.run([cargo, "build", "--release"], cwd=ROOT / "rust", check=True, timeout=600)
    return str(RUST_BIN)


# ---------------------------------------------------------------------------
# Quality scoring
# ---------------------------------------------------------------------------


def test_score_good_document_metrics() -> None:
    m = score_document(GOOD)
    assert m.char_count == len(GOOD)
    assert m.word_count > 30
    assert m.alpha_ratio > 0.8
    assert m.symbol_ratio < 0.05
    assert m.unique_word_ratio > 0.7
    assert m.line_dup_ratio == 0.0
    assert m.trigram_dup_ratio == 0.0
    assert m.shannon_entropy > 4.0
    assert m.is_boilerplate is False
    assert m.quality_score > 0.9
    assert m.length_bucket == policy.length_bucket(len(GOOD)) == 2
    assert m.quality_bucket == policy.quality_bucket(m.quality_score) == 3


def test_score_empty_document_is_all_zero() -> None:
    m = score_document("")
    assert m.char_count == 0
    assert m.word_count == 0
    assert m.quality_score == 0.0
    assert m.length_bucket == 0
    assert m.quality_bucket == 0
    assert m.shannon_entropy == 0.0
    assert m.is_boilerplate is False


def test_quality_score_is_bounded_and_deterministic() -> None:
    samples = [GOOD, OTHER_GOOD, "$#@! " * 30, "a" * 300, "1234 " * 50, "x", "\n\n"]
    for s in samples:
        a = score_document(s)
        b = score_document(s)
        assert a == b
        assert 0.0 <= a.quality_score <= 1.0
        for ratio in (a.alpha_ratio, a.symbol_ratio, a.unique_word_ratio, a.line_dup_ratio, a.trigram_dup_ratio):
            assert 0.0 <= ratio <= 1.0


def test_shannon_entropy_matches_reference() -> None:
    assert shannon_entropy_bits("") == 0.0
    assert shannon_entropy_bits("aaaa") == 0.0
    assert shannon_entropy_bits("ab") == pytest.approx(1.0)
    assert shannon_entropy_bits("abcd") == pytest.approx(2.0)
    text = GOOD
    n = len(text)
    ref = -sum((c / n) * math.log2(c / n) for c in Counter(text).values())
    assert shannon_entropy_bits(text) == pytest.approx(ref)


def test_good_document_is_kept_high_signal() -> None:
    rec = curate_document(GOOD, doc_index=3, doc_id="custom-id")
    assert rec.kept is True
    assert rec.decision == policy.DECISION_KEEP
    assert rec.tier == policy.TIER_HIGH_SIGNAL
    assert rec.reason == "high_signal"
    assert rec.doc_index == 3
    assert rec.doc_id == "custom-id"
    assert rec.text == GOOD
    assert rec.redactions == 0


def test_default_doc_id() -> None:
    assert curate_document(GOOD, doc_index=7).doc_id == "doc-7"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t", "too short", "a" * 31])
def test_empty_and_too_short_dropped(text: str) -> None:
    rec = curate_document(text)
    assert rec.kept is False
    assert rec.reason == "too_short"
    assert rec.tier == policy.TIER_REJECT


def test_min_chars_boundary() -> None:
    base = "quality text with varied words and more"
    short = base[:31]
    exact = base[:32]
    assert len(short) == 31 and len(exact) == 32
    assert curate_document(short).reason == "too_short"
    assert score_document(exact).length_bucket >= 1


def test_too_long_document_is_penalized() -> None:
    cfg = CurationConfig(max_chars=1000)
    normal = score_document(GOOD, cfg)
    long_doc = GOOD * 20
    assert len(long_doc) > cfg.max_chars
    penalized = score_document(long_doc, cfg)
    unpenalized = score_document(long_doc, CurationConfig(max_chars=10**9))
    assert penalized.quality_score < unpenalized.quality_score
    assert penalized.quality_score == pytest.approx(unpenalized.quality_score * 0.5, abs=2e-6)
    assert normal.quality_score > penalized.quality_score


def test_high_symbol_ratio_is_low_quality() -> None:
    text = "$#@! " * 40
    m = score_document(text)
    assert m.symbol_ratio > CurationConfig().max_symbol_ratio
    assert m.quality_bucket == 0
    rec = curate_document(text)
    assert rec.kept is False
    assert rec.reason == "low_quality"


def test_high_line_repetition_is_boilerplate() -> None:
    text = "\n".join(["the same repeated line of text here"] * 20)
    m = score_document(text)
    assert m.line_dup_ratio > 0.6
    assert m.is_boilerplate is True
    rec = curate_document(text)
    assert rec.kept is False
    assert rec.reason == "boilerplate"


def test_high_ngram_repetition_is_boilerplate() -> None:
    text = "ab " * 200
    m = score_document(text)
    assert m.trigram_dup_ratio > 0.55
    assert m.is_boilerplate is True
    assert curate_document(text).kept is False


def test_low_entropy_is_penalized() -> None:
    text = "a" * 500
    m = score_document(text)
    assert m.shannon_entropy == 0.0
    assert m.shannon_entropy < CurationConfig().min_entropy_bits
    assert m.quality_score < score_document(GOOD).quality_score
    assert m.quality_score <= 0.5


def test_low_alpha_ratio_penalized() -> None:
    digits = score_document("0123456789 " * 30)
    assert digits.alpha_ratio == 0.0
    assert digits.quality_score < 0.3


def test_boilerplate_markers_short_doc() -> None:
    text = "Privacy policy and cookie policy apply. Read them before you continue browsing."
    m = score_document(text)
    assert m.is_boilerplate is True


def test_boilerplate_footer_trimmed_then_kept() -> None:
    text = "Cookie Policy\n" + GOOD + "\nAll rights reserved"
    rec = curate_document(text)
    assert rec.text == GOOD
    assert rec.kept is True


def test_duplicate_flag_forces_drop() -> None:
    rec = curate_document(GOOD, is_duplicate=True)
    assert rec.kept is False
    assert rec.reason == "duplicate"
    assert rec.decision == policy.DECISION_DROP


# ---------------------------------------------------------------------------
# Boilerplate trimming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        ("body only", "body only"),
        ("Home | Menu\n\nNavigation\nReal body line\nTerms of Use", "Real body line"),
        ("Cookie Policy\nPrivacy Policy\nActual article text\nAll rights reserved\n", "Actual article text"),
        ("copyright © 2026", ""),
        ("Copyright (c) 2025 Example\nBody text\nSubscribe to our list", "Body text"),
        ("Sign in\nLog in\nMenu\nContent stays\n", "Content stays"),
        ("Intro\nCookie Policy appears mid text\nOutro", "Intro\nCookie Policy appears mid text\nOutro"),
        ("Terms of Use\r\nbody text here", "body text here"),
        ("  leading and trailing  ", "leading and trailing"),
    ],
)
def test_trim_boilerplate_lines(text: str, expected: str) -> None:
    assert trim_boilerplate_lines(text) == expected


def test_trim_disabled_keeps_boilerplate_lines() -> None:
    text = "Cookie Policy\n" + GOOD
    rec = curate_document(text, config=CurationConfig(trim_boilerplate=False))
    assert rec.text == text
    rec_ws = curate_document("  " + GOOD + "\n", config=CurationConfig(trim_boilerplate=False))
    assert rec_ws.text == GOOD


# ---------------------------------------------------------------------------
# Hygiene scrubbing (emails / IPv4)
# ---------------------------------------------------------------------------


def test_scrub_email_and_ipv4() -> None:
    text = "Contact Jane.Doe+x@Example.co.uk or bob@mail.example.com from 192.168.1.10 and 8.8.8.8."
    cleaned, n = scrub_hygiene_text(text)
    assert cleaned == "Contact [REDACTED_EMAIL] or [REDACTED_EMAIL] from [REDACTED_IP] and [REDACTED_IP]."
    assert n == 4


def test_scrub_leaves_clean_text_untouched() -> None:
    cleaned, n = scrub_hygiene_text(GOOD)
    assert cleaned == GOOD
    assert n == 0


def test_scrub_version_like_ipv4_is_still_matched() -> None:
    cleaned, n = scrub_hygiene_text("release 1.2.3.4 shipped")
    assert cleaned == "release [REDACTED_IP] shipped"
    assert n == 1


def test_scrub_disabled_by_default_enabled_by_config() -> None:
    text = GOOD + " Reach us at team@example.org or 10.0.0.1."
    default = curate_document(text)
    assert default.redactions == 0
    assert "team@example.org" in default.text
    scrubbed = curate_document(text, config=CurationConfig(scrub_hygiene=True))
    assert scrubbed.redactions == 2
    assert "team@example.org" not in scrubbed.text
    assert "10.0.0.1" not in scrubbed.text
    assert "[REDACTED_EMAIL]" in scrubbed.text and "[REDACTED_IP]" in scrubbed.text


# ---------------------------------------------------------------------------
# Corpus report
# ---------------------------------------------------------------------------


def test_curate_corpus_report_accounting() -> None:
    docs = [GOOD, OTHER_GOOD, "short", "$#@! " * 40, "\n".join(["dup line here again"] * 10), ""]
    ids = [f"id-{i}" for i in range(len(docs))]
    rep = curate_corpus(docs, doc_ids=ids)
    assert rep.total == len(docs)
    assert rep.kept + rep.dropped == rep.total
    assert rep.high_signal + rep.standard == rep.kept
    assert sum(rep.drop_reasons.values()) == rep.dropped
    assert rep.keep_rate == pytest.approx(rep.kept / rep.total)
    assert [r.doc_id for r in rep.records] == ids
    assert rep.kept_texts() == [r.text for r in rep.records if r.kept]
    assert rep.drop_reasons.get("too_short", 0) >= 2


def test_curate_corpus_empty() -> None:
    rep = curate_corpus([])
    assert rep.total == 0
    assert rep.keep_rate == 0.0
    assert rep.kept_texts() == []


def test_curate_corpus_partial_doc_ids() -> None:
    rep = curate_corpus([GOOD, OTHER_GOOD], doc_ids=["only-first"])
    assert [r.doc_id for r in rep.records] == ["only-first", "doc-1"]


# ---------------------------------------------------------------------------
# Python vs Rust parity
# ---------------------------------------------------------------------------

WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "data", "model", "training", "shard", "sequence", "packing", "quality", "entropy", "filter", "corpus", "alpha", "beta", "gamma", "delta", "river", "mountain", "ocean", "forest", "signal", "noise", "sample", "token"]


def _synthetic_corpus(n: int = 300, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    docs: list[str] = []
    for _ in range(n):
        count = rng.choice([0, 2, 5, 12, 30, 60, 120])
        lines = []
        for _ in range(rng.choice([1, 1, 2, 4])):
            ws = [rng.choice(WORDS) for _ in range(count)]
            if rng.random() < 0.2 and ws:
                ws = ws[:3] * (len(ws) // 3 + 1)
            lines.append(" ".join(ws))
        t = "\n".join(lines)
        r = rng.random()
        if r < 0.1:
            t = "Cookie Policy\n" + t + "\nAll rights reserved"
        elif r < 0.15:
            t = "Privacy policy and cookie policy apply. " + t
        elif r < 0.2:
            t = "$#@! " * 20 + t
        elif r < 0.25:
            t += " Contact Jane.Doe+x@Example.co.uk or bob@mail.example.com from 192.168.1.10 and 8.8.8.8."
        elif r < 0.3:
            t += " ☃ 日本語 © \u00a0tab\there"
        elif r < 0.33:
            t = t.upper()
        docs.append(t)
    docs += [
        "Home | Menu\n\nNavigation",
        "Terms of Use\r\nbody text here that is reasonably long and descriptive of the topic",
        "\u001c leading sep",
        "copyright © 2026",
        "aaaa",
        "ab ab ab ab ab ab ab",
        GOOD,
    ]
    return docs


def _py_expected(docs: list[str], cfg: CurationConfig) -> tuple[dict[str, object], list[dict[str, object]]]:
    rep = curate_corpus(docs, config=cfg)
    summary: dict[str, object] = {
        "total": rep.total,
        "kept": rep.kept,
        "dropped": rep.dropped,
        "high_signal": rep.high_signal,
        "standard": rep.standard,
        "keep_rate": round(rep.keep_rate, 4),
        "drop_reasons": rep.drop_reasons,
        "redactions": rep.redactions,
    }
    kept = [{"doc_id": r.doc_id, "tier": r.tier, "text": r.text} for r in rep.records if r.kept]
    return summary, kept


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)


@pytest.mark.parametrize("scrub", [False, True])
@pytest.mark.parametrize("jsonl", [False, True])
@pytest.mark.parametrize("min_chars", [32, 80])
def test_python_rust_curate_parity(
    rust_bin: str, tmp_path: Path, scrub: bool, jsonl: bool, min_chars: int
) -> None:
    docs = _synthetic_corpus()
    src = tmp_path / ("docs.jsonl" if jsonl else "docs.txt")
    if jsonl:
        # JSONL keeps embedded newlines; plain text is one doc per line.
        src.write_text("\n".join(json.dumps({"text": d}, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")
        loaded = docs
    else:
        flat = [" ".join(d.split()) for d in docs]
        flat = [d for d in flat if d]
        src.write_text("\n".join(flat) + "\n", encoding="utf-8")
        loaded = flat

    py_out = tmp_path / "py_kept.jsonl"
    rs_out = tmp_path / "rs_kept.jsonl"
    extra = ["--scrub-hygiene"] if scrub else []
    py = _run([shardmill_console_script(), "curate", str(src), "-o", str(py_out), "--min-chars", str(min_chars), *extra])
    rs = _run([rust_bin, "curate", str(src), "-o", str(rs_out), "--min-chars", str(min_chars), *extra])
    assert py.returncode == 0, py.stderr
    assert rs.returncode == 0, rs.stderr

    expected_summary, expected_kept = _py_expected(
        loaded, CurationConfig(min_chars=min_chars, scrub_hygiene=scrub)
    )
    py_summary = json.loads(py.stdout)
    rs_summary = json.loads(rs.stdout)
    assert py_summary == expected_summary
    assert rs_summary == expected_summary
    assert py_summary["total"] == len(loaded)

    def read_jsonl(p: Path) -> list[dict[str, object]]:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert read_jsonl(py_out) == expected_kept
    assert read_jsonl(rs_out) == expected_kept
    # Python escapes non-ASCII as backslash-uXXXX while Rust writes raw UTF-8; compare decoded records.
    assert read_jsonl(py_out) == read_jsonl(rs_out)
    if scrub:
        assert expected_summary["redactions"] > 0  # type: ignore[operator]
        # Well-formed addresses are redacted; deliberately malformed ones (e.g. ".a@b.cc") are not emails.
        for k in expected_kept:
            for addr in ("Jane.Doe+x@Example.co.uk", "bob@mail.example.com", "192.168.1.10", "8.8.8.8"):
                assert addr not in str(k["text"])
        assert any("[REDACTED_EMAIL]" in str(k["text"]) for k in expected_kept)


def test_rust_curate_missing_input_errors(rust_bin: str, tmp_path: Path) -> None:
    rs = _run([rust_bin, "curate", str(tmp_path / "missing.txt")])
    assert rs.returncode != 0
    assert "missing.txt" in rs.stderr
