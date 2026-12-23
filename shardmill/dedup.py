# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic exact SHA-256 and near-duplicate MinHash + LSH deduplication."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

_WS_RE = re.compile(r"\s+")
_MERSENNE_PRIME = (1 << 61) - 1
_MASK64 = (1 << 64) - 1


def normalize_text(text: str) -> str:
    """Canonical lowercase whitespace-collapsed normalization for dedup hashing."""
    return _WS_RE.sub(" ", text.strip().lower())


def exact_hash(text: str) -> str:
    """Return hex SHA-256 digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & _MASK64
    return h


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _permutation_coeffs(num_perm: int, seed: int) -> list[tuple[int, int]]:
    coeffs: list[tuple[int, int]] = []
    state = seed & _MASK64
    for _ in range(num_perm):
        state = _splitmix64(state)
        a = (state % (_MERSENNE_PRIME - 1)) + 1
        state = _splitmix64(state)
        b = state % _MERSENNE_PRIME
        coeffs.append((a, b))
    return coeffs


def word_shingles(text: str, ngram_size: int = 3) -> set[int]:
    """Hash word n-grams (or character n-grams if too few words) to 64-bit FNV-1a ints."""
    norm = normalize_text(text)
    if not norm:
        return set()
    tokens = norm.split(" ")
    if len(tokens) >= ngram_size:
        return {
            _fnv1a_64(" ".join(tokens[i : i + ngram_size]).encode("utf-8"))
            for i in range(len(tokens) - ngram_size + 1)
        }
    k = min(max(3, ngram_size), len(norm))
    return {_fnv1a_64(norm[i : i + k].encode("utf-8")) for i in range(len(norm) - k + 1)}


def minhash_signature(
    shingles: set[int],
    *,
    num_perm: int = 64,
    seed: int = 0x5A4D111,
    coeffs: Sequence[tuple[int, int]] | None = None,
) -> tuple[int, ...]:
    """Compute deterministic MinHash signature over 64-bit shingle hashes."""
    if not shingles:
        return tuple(_MERSENNE_PRIME for _ in range(num_perm))
    perm = coeffs if coeffs is not None else _permutation_coeffs(num_perm, seed)
    sig = [_MERSENNE_PRIME] * len(perm)
    for sh in shingles:
        x = sh % _MERSENNE_PRIME
        for i, (a, b) in enumerate(perm):
            v = (a * x + b) % _MERSENNE_PRIME
            sig[i] = min(sig[i], v)
    return tuple(sig)


def signature_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimated Jaccard similarity between two MinHash signatures."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b)
    return matches / len(sig_a)


def exact_jaccard(shingles_a: set[int], shingles_b: set[int]) -> float:
    """Exact Jaccard similarity between two shingle sets."""
    if not shingles_a and not shingles_b:
        return 1.0
    union = len(shingles_a | shingles_b)
    return (len(shingles_a & shingles_b) / union) if union else 0.0


def _choose_bands(num_perm: int, threshold: float) -> tuple[int, int]:
    """Pick (bands, rows_per_band) maximizing LSH sensitivity around threshold."""
    best_b = 1
    best_r = num_perm
    best_err = float("inf")
    for b in range(1, num_perm + 1):
        if num_perm % b != 0:
            continue
        r = num_perm // b
        approx_t = (1.0 / b) ** (1.0 / r)
        err = abs(approx_t - threshold)
        if err < best_err:
            best_err = err
            best_b = b
            best_r = r
    return best_b, best_r


@dataclass(frozen=True)
class DedupConfig:
    """Configuration for exact + MinHash LSH deduplication."""

    ngram_size: int = 3
    num_perm: int = 64
    jaccard_threshold: float = 0.80
    bands: int | None = None
    seed: int = 0x5A4D111
    verify_exact_jaccard: bool = True


@dataclass
class DedupReport:
    """Accounting report for exact and near-duplicate removal."""

    total: int = 0
    kept: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    kept_indices: list[int] = field(default_factory=list)
    dropped_indices: list[int] = field(default_factory=list)
    clusters: dict[int, list[int]] = field(default_factory=dict)

    @property
    def duplicate_rate(self) -> float:
        return ((self.exact_duplicates + self.near_duplicates) / self.total) if self.total else 0.0


def deduplicate_documents(
    documents: Iterable[str],
    config: DedupConfig | None = None,
) -> DedupReport:
    """Run exact SHA-256 + deterministic MinHash LSH deduplication.

    Keeps the first representative of each exact or near-duplicate cluster.
    """
    cfg = config or DedupConfig()
    if cfg.bands is not None:
        if cfg.num_perm % cfg.bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        bands = cfg.bands
        rows = cfg.num_perm // bands
    else:
        bands, rows = _choose_bands(cfg.num_perm, cfg.jaccard_threshold)

    coeffs = _permutation_coeffs(cfg.num_perm, cfg.seed)
    seen_exact: dict[str, int] = {}
    buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(bands)]
    kept_sigs: dict[int, tuple[int, ...]] = {}
    kept_shingles: dict[int, set[int]] = {}
    report = DedupReport()

    for idx, text in enumerate(documents):
        report.total += 1
        digest = exact_hash(text)
        if digest in seen_exact:
            rep = seen_exact[digest]
            report.exact_duplicates += 1
            report.dropped_indices.append(idx)
            report.clusters.setdefault(rep, [rep]).append(idx)
            continue

        shingles = word_shingles(text, cfg.ngram_size)
        sig = minhash_signature(shingles, num_perm=cfg.num_perm, seed=cfg.seed, coeffs=coeffs)

        candidates: set[int] = set()
        band_keys: list[tuple[int, ...]] = []
        for b in range(bands):
            start = b * rows
            key = sig[start : start + rows]
            band_keys.append(key)
            hits = buckets[b].get(key)
            if hits:
                candidates.update(hits)

        matched_rep: int | None = None
        for cand in sorted(candidates):
            sim = (
                exact_jaccard(shingles, kept_shingles[cand])
                if cfg.verify_exact_jaccard
                else signature_jaccard(sig, kept_sigs[cand])
            )
            if sim >= cfg.jaccard_threshold:
                matched_rep = cand
                break

        if matched_rep is not None:
            report.near_duplicates += 1
            report.dropped_indices.append(idx)
            report.clusters.setdefault(matched_rep, [matched_rep]).append(idx)
            continue

        seen_exact[digest] = idx
        kept_sigs[idx] = sig
        if cfg.verify_exact_jaccard:
            kept_shingles[idx] = shingles
        for b, key in enumerate(band_keys):
            buckets[b].setdefault(key, []).append(idx)
        report.kept += 1
        report.kept_indices.append(idx)
        report.clusters[idx] = [idx]

    return report


# ---------------------------------------------------------------------------
# Paragraph-level deduplication
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParagraphDedupConfig:
    """Configuration for cross-document paragraph deduplication."""

    min_paragraph_chars: int = 32
    max_occurrences: int = 1
    drop_empty_documents: bool = True


@dataclass
class ParagraphDedupReport:
    """Accounting report for paragraph-level deduplication."""

    total_documents: int = 0
    kept_documents: int = 0
    total_paragraphs: int = 0
    removed_paragraphs: int = 0
    documents: list[str] = field(default_factory=list)
    kept_indices: list[int] = field(default_factory=list)


def deduplicate_paragraphs(
    documents: Iterable[str],
    config: ParagraphDedupConfig | None = None,
) -> ParagraphDedupReport:
    """Remove duplicate paragraphs across a corpus while preserving unique paragraphs."""
    cfg = config or ParagraphDedupConfig()
    seen: dict[str, int] = {}
    report = ParagraphDedupReport()

    for idx, doc in enumerate(documents):
        report.total_documents += 1
        raw_paras = re.split(r"\n\s*\n+", doc.strip()) if doc.strip() else []
        kept_paras: list[str] = []
        for para in raw_paras:
            p_stripped = para.strip()
            if not p_stripped:
                continue
            report.total_paragraphs += 1
            if len(p_stripped) < cfg.min_paragraph_chars:
                kept_paras.append(p_stripped)
                continue
            h = exact_hash(p_stripped)
            count = seen.get(h, 0)
            if count >= cfg.max_occurrences:
                report.removed_paragraphs += 1
                continue
            seen[h] = count + 1
            kept_paras.append(p_stripped)

        if kept_paras or not cfg.drop_empty_documents:
            report.kept_documents += 1
            report.kept_indices.append(idx)
            report.documents.append("\n\n".join(kept_paras))

    return report


# ---------------------------------------------------------------------------
# Semantic deduplication (zero-dep hashed projection or custom embed_fn)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticDedupConfig:
    """Configuration for semantic cosine-similarity deduplication."""

    cosine_threshold: float = 0.88
    embedding_dim: int = 128
    char_ngram: int = 4


@dataclass
class SemanticDedupReport:
    """Accounting report for semantic deduplication."""

    total: int = 0
    kept: int = 0
    semantic_duplicates: int = 0
    kept_indices: list[int] = field(default_factory=list)
    dropped_indices: list[int] = field(default_factory=list)
    clusters: dict[int, list[int]] = field(default_factory=dict)


def hash_projection_embed(
    text: str,
    *,
    dim: int = 128,
    char_ngram: int = 4,
) -> list[float]:
    """Deterministic zero-dependency L2-normalized signed random-projection embedding.

    Hashes word unigrams, word bigrams, and character n-grams into a dense unit vector.
    """
    vec = [0.0] * dim
    norm = normalize_text(text)
    if not norm:
        return vec

    words = norm.split()
    features: list[str] = []
    for w in words:
        features.append(f"w:{w}")
    for i in range(len(words) - 1):
        features.append(f"b:{words[i]}_{words[i + 1]}")
    if len(norm) >= char_ngram:
        step = max(1, len(norm) // 512)
        for i in range(0, len(norm) - char_ngram + 1, step):
            features.append(f"c:{norm[i : i + char_ngram]}")

    for feat in features:
        h = hashlib.sha256(feat.encode("utf-8")).digest()
        val = int.from_bytes(h[:8], "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 63) == 0) else -1.0
        vec[bucket] += sign

    mag = sum(x * x for x in vec) ** 0.5
    if mag > 0.0:
        inv = 1.0 / mag
        vec = [x * inv for x in vec]
    return vec


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def semantic_deduplicate(
    documents: Iterable[str],
    config: SemanticDedupConfig | None = None,
    *,
    embed_fn: Any = None,
) -> SemanticDedupReport:
    """Deduplicate semantically similar documents using cosine similarity.

    Uses zero-dependency deterministic hashed projections by default. Pass any
    embed_fn(docs) returning dense vectors (e.g. from sentence-transformers)
    for neural semantic deduplication.
    """
    cfg = config or SemanticDedupConfig()
    docs = list(documents)
    report = SemanticDedupReport(total=len(docs))
    if not docs:
        return report

    if embed_fn is not None:
        raw_vecs = embed_fn(docs)
        vectors: list[list[float]] = []
        for v in raw_vecs:
            vf = [float(x) for x in v]
            mag = sum(x * x for x in vf) ** 0.5
            vectors.append([x / mag for x in vf] if mag > 0.0 else vf)
    else:
        vectors = [
            hash_projection_embed(d, dim=cfg.embedding_dim, char_ngram=cfg.char_ngram)
            for d in docs
        ]

    kept_vecs: list[tuple[int, list[float]]] = []
    for idx, vec in enumerate(vectors):
        matched_rep: int | None = None
        for rep_idx, rep_vec in kept_vecs:
            if _cosine_sim(vec, rep_vec) >= cfg.cosine_threshold:
                matched_rep = rep_idx
                break
        if matched_rep is not None:
            report.semantic_duplicates += 1
            report.dropped_indices.append(idx)
            report.clusters.setdefault(matched_rep, [matched_rep]).append(idx)
        else:
            kept_vecs.append((idx, vec))
            report.kept += 1
            report.kept_indices.append(idx)
            report.clusters[idx] = [idx]

    return report
