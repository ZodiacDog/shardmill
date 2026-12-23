# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic document curation, language detection, Gopher/C4 presets, and hygiene scrubbing."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from . import policy

_BOILERPLATE_MARKERS = (
    "all rights reserved",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms and conditions",
    "subscribe to our newsletter",
    "accept all cookies",
    "enable javascript",
    "skip to main content",
    "sign up for our",
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:copyright\s*(?:©|\(c\))?|all rights reserved|cookie policy|privacy policy|"
    r"terms of (?:service|use)|subscribe to|sign in|log in|menu|navigation|home\s*\|).*$",
    re.IGNORECASE,
)

# Optional hygiene patterns (redacts email addresses and IPv4 addresses if enabled)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Compact deterministic stopword sets for zero-dependency Latin-script language detection
_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "of", "to", "in", "is", "that", "for", "it", "with", "as", "was",
        "on", "are", "by", "this", "be", "from", "or", "an", "which", "have", "not", "at",
        "we", "can", "their", "has", "more", "will", "into", "than", "each", "when",
    }),
    "es": frozenset({
        "el", "la", "de", "que", "y", "en", "los", "del", "se", "las", "por", "un",
        "para", "con", "una", "su", "al", "es", "lo", "como", "más", "pero", "sus", "este",
    }),
    "fr": frozenset({
        "le", "de", "un", "être", "et", "à", "il", "avoir", "ne", "je", "son", "que",
        "se", "qui", "ce", "dans", "en", "du", "elle", "au", "pour", "pas", "les", "des", "une", "sur",
    }),
    "de": frozenset({
        "der", "die", "und", "in", "den", "von", "zu", "das", "mit", "sich", "des", "auf",
        "für", "ist", "im", "dem", "nicht", "ein", "eine", "als", "auch", "es", "an", "werden",
    }),
    "pt": frozenset({
        "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com", "não", "uma",
        "os", "no", "se", "na", "por", "mais", "as", "dos", "como", "mas", "ao", "ele",
    }),
    "it": frozenset({
        "di", "e", "il", "la", "che", "in", "un", "a", "per", "una", "non", "del",
        "con", "si", "da", "le", "al", "sono", "come", "anche", "della", "dei", "gli", "nel",
    }),
    "nl": frozenset({
        "de", "van", "een", "het", "en", "in", "is", "dat", "op", "te", "zijn", "voor",
        "met", "niet", "aan", "ook", "als", "maar", "om", "naar", "bij", "uit", "door", "over",
    }),
}

_GOPHER_STOPWORDS = frozenset({"the", "be", "to", "of", "and", "that", "have", "with"})
_C4_BAD_SUBSTRINGS = ("lorem ipsum", "javascript", "{", "}")


def detect_language(text: str) -> tuple[str, float]:
    """Deterministic zero-dependency language detector (ISO 639-1 code, confidence in [0, 1]).

    Detects non-Latin scripts (ru/Cyrillic, zh/Han, ja/Kana, ko/Hangul, ar/Arabic) by Unicode
    character ranges, and Latin-script languages (en, es, fr, de, pt, it, nl) by stopword density.
    """
    if not text or not text.strip():
        return ("unknown", 0.0)

    script_counts: Counter[str] = Counter()
    total_alpha = 0
    for ch in text:
        if not ch.isalpha():
            continue
        total_alpha += 1
        cp = ord(ch)
        if 0x0400 <= cp <= 0x04FF:
            script_counts["ru"] += 1
        elif 0x3040 <= cp <= 0x30FF:
            script_counts["ja"] += 1
        elif 0xAC00 <= cp <= 0xD7AF:
            script_counts["ko"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            script_counts["zh"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            script_counts["ar"] += 1
        elif cp < 0x0250:
            script_counts["latin"] += 1

    if total_alpha == 0:
        return ("unknown", 0.0)

    # Japanese uses both Kana and Han characters
    if script_counts["ja"] > 0 and (script_counts["ja"] + script_counts["zh"]) / total_alpha >= 0.4:
        conf = min(1.0, (script_counts["ja"] + script_counts["zh"]) / total_alpha)
        return ("ja", round(conf, 4))

    for non_latin in ("ru", "ko", "zh", "ar"):
        ratio = script_counts[non_latin] / total_alpha
        if ratio >= 0.40:
            return (non_latin, round(min(1.0, ratio), 4))

    words = [w.lower() for w in _ALPHA_WORD_RE.findall(text)]
    if len(words) < 3:
        return ("unknown", 0.0)

    scores: dict[str, int] = {}
    for lang, sw in _LANG_STOPWORDS.items():
        scores[lang] = sum(1 for w in words if w in sw)

    # Deterministic tie-breaking: highest count, then alphabetical language code
    best_lang, best_hits = min(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if best_hits == 0:
        return ("unknown", 0.0)

    second_hits = max((v for k, v in scores.items() if k != best_lang), default=0)
    density = best_hits / len(words)
    margin = (best_hits - second_hits) / max(best_hits, 1)
    confidence = min(1.0, max(0.0, 0.55 * min(1.0, density * 3.0) + 0.45 * margin))
    return (best_lang, round(confidence, 4))


def check_gopher_rules(text: str, words: Sequence[str]) -> str | None:
    """Evaluate Gopher (Rae et al. 2021) document quality heuristics. Returns failure reason or None."""
    n = len(words)
    if n < 50 or n > 100_000:
        return "gopher_word_count"
    mean_len = sum(len(w) for w in words) / n
    if mean_len < 3.0 or mean_len > 10.0:
        return "gopher_mean_word_len"
    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    if alpha_words / n < 0.80:
        return "gopher_alpha_words"
    hash_count = text.count("#")
    ellipsis_count = text.count("...")
    if (hash_count / n) > 0.10 or (ellipsis_count / n) > 0.10:
        return "gopher_symbol_ratio"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        bullet_lines = sum(1 for ln in lines if ln.startswith(("-", "*", "•")))
        ellipsis_lines = sum(1 for ln in lines if ln.endswith(("...", "…")))
        if bullet_lines / len(lines) > 0.90:
            return "gopher_bullet_lines"
        if ellipsis_lines / len(lines) > 0.30:
            return "gopher_ellipsis_lines"
    stop_hits = sum(1 for w in words if w in _GOPHER_STOPWORDS)
    if stop_hits < 2:
        return "gopher_stopwords"
    return None


def check_c4_rules(text: str) -> str | None:
    """Evaluate C4 (Raffel et al. 2020) document quality heuristics. Returns failure reason or None."""
    lower = text.lower()
    for bad in _C4_BAD_SUBSTRINGS:
        if bad in lower:
            return "c4_bad_substring"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "c4_empty"
    valid_lines = 0
    for ln in lines:
        if len(ln.split()) >= 5 and ln[-1] in (".", "!", "?", '"', "'", "”"):
            valid_lines += 1
    if valid_lines < 1 or (valid_lines / len(lines)) < 0.50:
        return "c4_terminal_punctuation"
    return None


@dataclass(frozen=True)
class CurationConfig:
    """Configuration for deterministic document curation."""

    min_chars: int = 32
    max_chars: int = 200_000
    min_alpha_ratio: float = 0.50
    max_symbol_ratio: float = 0.25
    max_line_dup_ratio: float = 0.45
    max_ngram_dup_ratio: float = 0.40
    min_entropy_bits: float = 2.2
    trim_boilerplate: bool = True
    scrub_hygiene: bool = False
    preset: str = "default"
    allowed_languages: tuple[str, ...] | None = None
    min_lang_confidence: float = 0.25

    @classmethod
    def from_preset(
        cls,
        preset: str = "default",
        *,
        allowed_languages: Sequence[str] | None = None,
        scrub_hygiene: bool = False,
    ) -> CurationConfig:
        """Build a CurationConfig from a named preset: 'default', 'gopher', 'c4', or 'strict'."""
        p = preset.lower()
        langs = tuple(lang.lower() for lang in allowed_languages) if allowed_languages else None
        if p == "default":
            return cls(preset="default", allowed_languages=langs, scrub_hygiene=scrub_hygiene)
        if p == "gopher":
            return cls(
                min_chars=200,
                max_chars=500_000,
                min_alpha_ratio=0.60,
                max_symbol_ratio=0.15,
                max_line_dup_ratio=0.35,
                max_ngram_dup_ratio=0.30,
                min_entropy_bits=2.5,
                preset="gopher",
                allowed_languages=langs,
                scrub_hygiene=scrub_hygiene,
            )
        if p == "c4":
            return cls(
                min_chars=100,
                max_chars=200_000,
                min_alpha_ratio=0.55,
                max_symbol_ratio=0.20,
                max_line_dup_ratio=0.40,
                max_ngram_dup_ratio=0.35,
                min_entropy_bits=2.4,
                preset="c4",
                allowed_languages=langs,
                scrub_hygiene=scrub_hygiene,
            )
        if p == "strict":
            return cls(
                min_chars=128,
                max_chars=150_000,
                min_alpha_ratio=0.65,
                max_symbol_ratio=0.12,
                max_line_dup_ratio=0.25,
                max_ngram_dup_ratio=0.25,
                min_entropy_bits=2.8,
                preset="strict",
                allowed_languages=langs,
                scrub_hygiene=scrub_hygiene,
            )
        raise ValueError(f"Unknown curation preset {preset!r} (expected default, gopher, c4, strict)")


@dataclass(frozen=True)
class DocumentMetrics:
    """Measured quality signals for a single document."""

    char_count: int
    word_count: int
    alpha_ratio: float
    symbol_ratio: float
    unique_word_ratio: float
    line_dup_ratio: float
    trigram_dup_ratio: float
    shannon_entropy: float
    is_boilerplate: bool
    quality_score: float
    length_bucket: int
    quality_bucket: int


@dataclass(frozen=True)
class CurationRecord:
    """Decision record for one input document."""

    doc_index: int
    doc_id: str
    decision: int
    tier: int
    reason: str
    text: str
    metrics: DocumentMetrics
    redactions: int = 0
    language: str = "unknown"
    lang_confidence: float = 0.0

    @property
    def kept(self) -> bool:
        return self.decision == policy.DECISION_KEEP


@dataclass
class CurationReport:
    """Aggregate report across a curated batch."""

    total: int = 0
    kept: int = 0
    dropped: int = 0
    high_signal: int = 0
    standard: int = 0
    redactions: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    records: list[CurationRecord] = field(default_factory=list)

    @property
    def keep_rate(self) -> float:
        return (self.kept / self.total) if self.total else 0.0

    def kept_texts(self) -> list[str]:
        return [r.text for r in self.records if r.kept]


def trim_boilerplate_lines(text: str) -> str:
    """Remove leading/trailing boilerplate navigation/footer lines."""
    lines = text.splitlines()
    if not lines:
        return ""
    start = 0
    end = len(lines)
    while start < end and (not lines[start].strip() or _BOILERPLATE_LINE_RE.match(lines[start])):
        start += 1
    while end > start and (not lines[end - 1].strip() or _BOILERPLATE_LINE_RE.match(lines[end - 1])):
        end -= 1
    return "\n".join(lines[start:end]).strip()


def scrub_hygiene_text(text: str) -> tuple[str, int]:
    """Redact email addresses and IPv4 addresses."""
    count = 0

    def _sub(pattern: re.Pattern[str], repl: str, src: str) -> str:
        nonlocal count
        out, n = pattern.subn(repl, src)
        count += n
        return out

    cleaned = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", text)
    cleaned = _sub(_IPV4_RE, "[REDACTED_IP]", cleaned)
    return cleaned, count


def shannon_entropy_bits(text: str) -> float:
    """Compute character-level Shannon entropy in bits per character."""
    if not text:
        return 0.0
    n = len(text)
    counts = Counter(text)
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def _repetition_ratios(text: str, words: list[str]) -> tuple[float, float]:
    lines = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        line_dup = 1.0 - (len(set(lines)) / len(lines))
    else:
        line_dup = 0.0

    if len(words) >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        trigram_dup = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        trigram_dup = 0.0
    return line_dup, trigram_dup


def _detect_boilerplate(text: str, line_dup_ratio: float, trigram_dup_ratio: float) -> bool:
    lower = text.lower()
    marker_hits = sum(1 for m in _BOILERPLATE_MARKERS if m in lower)
    if marker_hits >= 2:
        return True
    if marker_hits == 1 and len(text) < 400:
        return True
    return bool(line_dup_ratio > 0.6 or trigram_dup_ratio > 0.55)


def score_document(text: str, config: CurationConfig | None = None) -> DocumentMetrics:
    """Compute deterministic quality metrics and SCRAWL buckets for a document."""
    cfg = config or CurationConfig()
    char_count = len(text)
    if char_count == 0:
        return DocumentMetrics(
            char_count=0,
            word_count=0,
            alpha_ratio=0.0,
            symbol_ratio=0.0,
            unique_word_ratio=0.0,
            line_dup_ratio=0.0,
            trigram_dup_ratio=0.0,
            shannon_entropy=0.0,
            is_boilerplate=False,
            quality_score=0.0,
            length_bucket=0,
            quality_bucket=0,
        )

    alpha = sum(1 for ch in text if ch.isalpha())
    alnum_or_space = sum(1 for ch in text if ch.isalnum() or ch.isspace())
    symbols = char_count - alnum_or_space
    alpha_ratio = alpha / char_count
    symbol_ratio = symbols / char_count

    words = [w.lower() for w in _WORD_RE.findall(text)]
    word_count = len(words)
    unique_word_ratio = (len(set(words)) / word_count) if word_count else 0.0
    line_dup_ratio, trigram_dup_ratio = _repetition_ratios(text, words)
    entropy = shannon_entropy_bits(text)
    is_bp = _detect_boilerplate(text, line_dup_ratio, trigram_dup_ratio)

    alpha_component = min(1.0, alpha_ratio / max(cfg.min_alpha_ratio, 1e-6))
    symbol_component = max(0.0, 1.0 - (symbol_ratio / max(cfg.max_symbol_ratio * 2.0, 1e-6)))
    vocab_component = min(1.0, unique_word_ratio / 0.55) if word_count >= 5 else 0.25
    rep_penalty = max(line_dup_ratio, trigram_dup_ratio)
    rep_component = max(0.0, 1.0 - rep_penalty * 1.4)
    ent_component = min(1.0, max(0.0, (entropy - 1.0) / 3.2))

    raw_score = (
        0.25 * alpha_component
        + 0.15 * symbol_component
        + 0.20 * vocab_component
        + 0.25 * rep_component
        + 0.15 * ent_component
    )
    if char_count > cfg.max_chars:
        raw_score *= 0.5
    if entropy < cfg.min_entropy_bits and char_count >= cfg.min_chars:
        raw_score *= 0.5
    if alpha_ratio < cfg.min_alpha_ratio * 0.5:
        raw_score *= 0.4
    if line_dup_ratio > cfg.max_line_dup_ratio or trigram_dup_ratio > cfg.max_ngram_dup_ratio:
        raw_score *= 0.5

    quality = max(0.0, min(1.0, round(raw_score, 6)))
    len_b = policy.length_bucket(char_count, min_chars=cfg.min_chars)
    qual_b = policy.quality_bucket(quality)

    return DocumentMetrics(
        char_count=char_count,
        word_count=word_count,
        alpha_ratio=round(alpha_ratio, 6),
        symbol_ratio=round(symbol_ratio, 6),
        unique_word_ratio=round(unique_word_ratio, 6),
        line_dup_ratio=round(line_dup_ratio, 6),
        trigram_dup_ratio=round(trigram_dup_ratio, 6),
        shannon_entropy=round(entropy, 6),
        is_boilerplate=is_bp,
        quality_score=quality,
        length_bucket=len_b,
        quality_bucket=qual_b,
    )


def curate_document(
    text: str,
    *,
    doc_index: int = 0,
    doc_id: str | None = None,
    is_duplicate: bool = False,
    config: CurationConfig | None = None,
) -> CurationRecord:
    """Clean, score, and gate a single document through SCRAWL-parity curation_gate."""
    cfg = config or CurationConfig()
    cleaned = trim_boilerplate_lines(text) if cfg.trim_boilerplate else text.strip()
    redactions = 0
    if cfg.scrub_hygiene:
        cleaned, redactions = scrub_hygiene_text(cleaned)

    metrics = score_document(cleaned, cfg)
    decision, tier = policy.curation_gate(
        metrics.length_bucket,
        metrics.quality_bucket,
        1 if metrics.is_boilerplate else 0,
        1 if is_duplicate else 0,
    )

    if decision == policy.DECISION_KEEP:
        reason = "high_signal" if tier == policy.TIER_HIGH_SIGNAL else "standard"
    elif is_duplicate:
        reason = "duplicate"
    elif metrics.length_bucket <= 0:
        reason = "too_short"
    elif metrics.is_boilerplate:
        reason = "boilerplate"
    else:
        reason = "low_quality"

    lang = "unknown"
    lang_conf = 0.0
    if decision == policy.DECISION_KEEP and cfg.allowed_languages is not None:
        lang, lang_conf = detect_language(cleaned)
        if lang not in cfg.allowed_languages or lang_conf < cfg.min_lang_confidence:
            decision = policy.DECISION_DROP
            tier = policy.TIER_REJECT
            reason = f"language_mismatch:{lang}"

    if decision == policy.DECISION_KEEP and cfg.preset == "gopher":
        words = [w.lower() for w in _WORD_RE.findall(cleaned)]
        gopher_fail = check_gopher_rules(cleaned, words)
        if gopher_fail is not None:
            decision = policy.DECISION_DROP
            tier = policy.TIER_REJECT
            reason = gopher_fail
    elif decision == policy.DECISION_KEEP and cfg.preset == "c4":
        c4_fail = check_c4_rules(cleaned)
        if c4_fail is not None:
            decision = policy.DECISION_DROP
            tier = policy.TIER_REJECT
            reason = c4_fail

    return CurationRecord(
        doc_index=doc_index,
        doc_id=doc_id or f"doc-{doc_index}",
        decision=decision,
        tier=tier,
        reason=reason,
        text=cleaned,
        metrics=metrics,
        redactions=redactions,
        language=lang,
        lang_confidence=lang_conf,
    )


def curate_corpus(
    documents: Iterable[str],
    *,
    doc_ids: Sequence[str] | None = None,
    config: CurationConfig | None = None,
) -> CurationReport:
    """Curate an iterable of documents and return an aggregate CurationReport."""
    cfg = config or CurationConfig()
    report = CurationReport()
    for idx, text in enumerate(documents):
        did = doc_ids[idx] if doc_ids is not None and idx < len(doc_ids) else f"doc-{idx}"
        rec = curate_document(text, doc_index=idx, doc_id=did, config=cfg)
        report.total += 1
        report.redactions += rec.redactions
        report.records.append(rec)
        if rec.kept:
            report.kept += 1
            if rec.tier == policy.TIER_HIGH_SIGNAL:
                report.high_signal += 1
            else:
                report.standard += 1
        else:
            report.dropped += 1
            report.drop_reasons[rec.reason] = report.drop_reasons.get(rec.reason, 0) + 1
    return report
