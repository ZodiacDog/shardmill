# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""Helpers for measuring FLUX against JSON on your own sample payloads."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .client import FluxClient


def measure(samples: Iterable[Any]) -> list[dict]:
    """compare_sizes() for each sample plus a round-trip check."""
    client = FluxClient()
    rows = []
    for sample in samples:
        row = client.compare_sizes(sample)
        row["decoded_ok"] = client.decode(client.encode(sample)) == sample
        rows.append(row)
    return rows
