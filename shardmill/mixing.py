# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic multi-source dataset mixing and temperature-scaled sampling."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MixingConfig:
    """Configuration for deterministic dataset mixing."""

    weights: dict[str, float] | None = None
    temperature: float = 1.0
    total_samples: int | None = None
    seed: int = 0x5A4D111
    allow_upsampling: bool = True


@dataclass
class MixingReport:
    """Accounting report for mixed dataset output."""

    total_output: int = 0
    source_counts: dict[str, int] = field(default_factory=dict)
    effective_weights: dict[str, float] = field(default_factory=dict)
    documents: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def compute_temperature_weights(
    sizes: Mapping[str, int],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute temperature-scaled sampling probabilities p_i proportional to n_i^(1/T)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    raw = {k: (float(max(v, 0)) ** (1.0 / temperature)) if v > 0 else 0.0 for k, v in sizes.items()}
    total = sum(raw.values())
    if total <= 0.0:
        return {k: 0.0 for k in sizes}
    return {k: v / total for k, v in raw.items()}


def mix_datasets(
    datasets: Mapping[str, Sequence[str]],
    config: MixingConfig | None = None,
) -> MixingReport:
    """Mix multiple named document sources deterministically using explicit or temperature weights."""
    cfg = config or MixingConfig()
    non_empty = {k: list(v) for k, v in sorted(datasets.items()) if v}
    report = MixingReport()
    if not non_empty:
        return report

    if cfg.weights is not None:
        raw_w = {k: max(0.0, float(cfg.weights.get(k, 0.0))) for k in non_empty}
        w_sum = sum(raw_w.values())
        if w_sum <= 0.0:
            raise ValueError("Sum of mixing weights for non-empty sources must be > 0")
        eff_weights = {k: v / w_sum for k, v in raw_w.items()}
    else:
        sizes = {k: len(v) for k, v in non_empty.items()}
        eff_weights = compute_temperature_weights(sizes, temperature=cfg.temperature)

    report.effective_weights = {k: round(v, 6) for k, v in eff_weights.items()}
    target_total = cfg.total_samples if cfg.total_samples is not None else sum(len(v) for v in non_empty.values())
    if target_total <= 0:
        return report

    rng = random.Random(cfg.seed)
    names = sorted(non_empty.keys())
    cursors: dict[str, int] = {k: 0 for k in names}
    orders: dict[str, list[int]] = {}
    for k in names:
        order = list(range(len(non_empty[k])))
        rng.shuffle(order)
        orders[k] = order

    # Smooth weighted round-robin (deterministic deficit scheduling) so proportions match weights closely
    deficits: dict[str, float] = {k: 0.0 for k in names}
    exhausted: set[str] = set()

    for _ in range(target_total):
        active = [k for k in names if k not in exhausted and eff_weights[k] > 0.0]
        if not active:
            break
        for k in active:
            deficits[k] += eff_weights[k]
        chosen = max(active, key=lambda k: (deficits[k], k))
        deficits[chosen] -= 1.0

        docs = non_empty[chosen]
        pos = cursors[chosen]
        if pos >= len(docs):
            if not cfg.allow_upsampling:
                exhausted.add(chosen)
                continue
            pos = 0
            cursors[chosen] = 0
            rng.shuffle(orders[chosen])

        doc_idx = orders[chosen][pos]
        cursors[chosen] = pos + 1
        if cursors[chosen] >= len(docs) and not cfg.allow_upsampling:
            exhausted.add(chosen)

        report.documents.append(docs[doc_idx])
        report.sources.append(chosen)
        report.source_counts[chosen] = report.source_counts.get(chosen, 0) + 1
        report.total_output += 1

    return report
