# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic n-gram decontamination against evaluation benchmarks."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field

from .dedup import normalize_text


def _word_ngrams(text: str, n: int) -> set[bytes]:
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    out: set[bytes] = set()
    for i in range(len(words) - n + 1):
        gram = " ".join(words[i : i + n]).encode("utf-8")
        out.add(hashlib.sha256(gram).digest()[:16])
    return out


@dataclass(frozen=True)
class DecontamConfig:
    """Configuration for n-gram benchmark decontamination."""

    ngram_size: int = 13
    max_overlapping_ngrams: int = 0


@dataclass
class DecontamReport:
    """Accounting report for benchmark decontamination."""

    total: int = 0
    clean: int = 0
    contaminated: int = 0
    clean_indices: list[int] = field(default_factory=list)
    contaminated_indices: list[int] = field(default_factory=list)
    match_counts: dict[int, int] = field(default_factory=dict)

    @property
    def contamination_rate(self) -> float:
        return (self.contaminated / self.total) if self.total else 0.0


class EvalIndex:
    """Hashed n-gram index built from one or more evaluation benchmark corpora."""

    def __init__(self, ngram_size: int = 13) -> None:
        if ngram_size < 1:
            raise ValueError("ngram_size must be >= 1")
        self.ngram_size = ngram_size
        self._ngrams: set[bytes] = set()
        self.eval_docs = 0

    def add_documents(self, eval_docs: Iterable[str]) -> int:
        added = 0
        for doc in eval_docs:
            self.eval_docs += 1
            grams = _word_ngrams(doc, self.ngram_size)
            before = len(self._ngrams)
            self._ngrams.update(grams)
            added += len(self._ngrams) - before
        return added

    def overlap_count(self, text: str) -> int:
        if not self._ngrams:
            return 0
        grams = _word_ngrams(text, self.ngram_size)
        return sum(1 for g in grams if g in self._ngrams)

    def __len__(self) -> int:
        return len(self._ngrams)


def decontaminate_documents(
    documents: Iterable[str],
    eval_documents: Iterable[str],
    config: DecontamConfig | None = None,
) -> DecontamReport:
    """Filter out training documents that overlap with evaluation n-grams."""
    cfg = config or DecontamConfig()
    index = EvalIndex(ngram_size=cfg.ngram_size)
    index.add_documents(eval_documents)

    report = DecontamReport()
    for idx, doc in enumerate(documents):
        report.total += 1
        hits = index.overlap_count(doc)
        if hits > cfg.max_overlapping_ngrams:
            report.contaminated += 1
            report.contaminated_indices.append(idx)
            report.match_counts[idx] = hits
        else:
            report.clean += 1
            report.clean_indices.append(idx)
    return report
