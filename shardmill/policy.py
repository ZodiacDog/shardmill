# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic SCRAWL v1.5.0-parity policy gates for shardmill.

All three functions have exact 1-to-1 parity with:
- scrawl/curation_gate.scrawl
- scrawl/pack_policy.scrawl
- scrawl/curriculum_gate.scrawl
- rust/src/policy.rs
"""

from __future__ import annotations

# Curation decisions & tiers
DECISION_DROP = 0
DECISION_KEEP = 1

TIER_REJECT = 0
TIER_STANDARD = 1
TIER_HIGH_SIGNAL = 2

# Pack actions
PACK_SKIP = 0
PACK_BFD = 1
PACK_SPLIT_AND_PACK = 2
PACK_ISOLATE_BLOCK = 3

# Curriculum sample weights & clip modes
WEIGHT_SKIP = 0
WEIGHT_NORMAL = 1
WEIGHT_HIGH_SIGNAL = 2

CLIP_NONE = 0
CLIP_SOFT = 1
CLIP_HARD = 2


def length_bucket(char_count: int, min_chars: int = 32) -> int:
    """Map document character length to SCRAWL bucket 0..3."""
    if char_count < min_chars:
        return 0
    if char_count < 200:
        return 1
    if char_count < 2000:
        return 2
    return 3


def quality_bucket(score: float) -> int:
    """Map normalized quality score in [0, 1] to SCRAWL bucket 0..3."""
    if score < 0.30:
        return 0
    if score < 0.55:
        return 1
    if score < 0.78:
        return 2
    return 3


def seq_len_class(token_count: int, context_len: int, min_tokens: int = 4) -> int:
    """Map tokenized sequence length to SCRAWL class 0..3."""
    if token_count < min_tokens:
        return 0
    if token_count < max(min_tokens + 1, context_len // 4):
        return 1
    if token_count <= context_len:
        return 2
    return 3


def bin_util_bucket(utilization: float) -> int:
    """Map bin utilization ratio in [0, 1] to SCRAWL bucket 0..2."""
    if utilization < 0.50:
        return 0
    if utilization < 0.85:
        return 1
    return 2


def loss_ratio_bucket(loss_ratio: float) -> int:
    """Map (sample_loss / running_median_loss) to SCRAWL bucket 0..3."""
    if loss_ratio < 0.65:
        return 0
    if loss_ratio < 1.35:
        return 1
    if loss_ratio < 2.50:
        return 2
    return 3


def grad_norm_bucket(grad_norm: float, max_grad_norm: float = 1.0) -> int:
    """Map gradient L2 norm to SCRAWL bucket 0..2."""
    if max_grad_norm <= 0.0:
        return 0
    if grad_norm <= max_grad_norm:
        return 0
    if grad_norm <= 2.0 * max_grad_norm:
        return 1
    return 2


def curation_gate(
    len_b: int,
    qual_b: int,
    is_boilerplate: int,
    is_duplicate: int,
) -> tuple[int, int]:
    """Return (decision, tier) matching scrawl/curation_gate.scrawl."""
    if is_duplicate or len_b <= 0:
        return (DECISION_DROP, TIER_REJECT)
    if is_boilerplate:
        if qual_b >= 3 and len_b >= 2:
            return (DECISION_KEEP, TIER_STANDARD)
        return (DECISION_DROP, TIER_REJECT)
    if qual_b <= 0:
        return (DECISION_DROP, TIER_REJECT)
    if qual_b == 1:
        if len_b >= 2:
            return (DECISION_KEEP, TIER_STANDARD)
        return (DECISION_DROP, TIER_REJECT)
    if qual_b == 2:
        if len_b >= 3:
            return (DECISION_KEEP, TIER_HIGH_SIGNAL)
        return (DECISION_KEEP, TIER_STANDARD)
    # qual_b >= 3
    if len_b >= 2:
        return (DECISION_KEEP, TIER_HIGH_SIGNAL)
    return (DECISION_KEEP, TIER_STANDARD)


def pack_policy(
    len_cls: int,
    util_b: int,
    boundary_mode: int,
    shard_near_full: int,
) -> tuple[int, int]:
    """Return (pack_action, flush_shard) matching scrawl/pack_policy.scrawl."""
    flush = 1 if shard_near_full else 0
    if len_cls <= 0:
        return (PACK_SKIP, flush)
    if len_cls >= 3:
        if util_b >= 2:
            flush = 1
        return (PACK_SPLIT_AND_PACK, flush)
    if boundary_mode:
        return (PACK_ISOLATE_BLOCK, flush)
    return (PACK_BFD, flush)


def curriculum_gate(
    loss_b: int,
    grad_b: int,
    in_warmup: int,
    online_filter: int,
) -> tuple[int, int]:
    """Return (sample_weight, clip_mode) matching scrawl/curriculum_gate.scrawl."""
    if grad_b >= 2:
        clip_mode = CLIP_HARD
    elif grad_b == 1:
        clip_mode = CLIP_SOFT
    else:
        clip_mode = CLIP_NONE

    if grad_b >= 2 and loss_b >= 3:
        return (WEIGHT_SKIP, clip_mode)
    if in_warmup or not online_filter:
        return (WEIGHT_NORMAL, clip_mode)
    if loss_b <= 0:
        return (WEIGHT_SKIP, clip_mode)
    if loss_b == 2:
        return (WEIGHT_HIGH_SIGNAL, clip_mode)
    return (WEIGHT_NORMAL, clip_mode)


# Admission v2 actions & routes
ADMIT_DROP = 0
ADMIT_KEEP_NORMAL = 1
ADMIT_KEEP_PRIORITY = 2

ROUTE_REJECT = 0
ROUTE_TRAIN_MAIN = 1
ROUTE_EVAL_QUARANTINE = 2


def admission_v2_gate(
    lang_match: int,
    is_contaminated: int,
    is_semantic_dup: int,
    base_tier: int,
) -> tuple[int, int]:
    """Return (admission_action, route) matching scrawl/admission_v2_gate.scrawl."""
    if is_contaminated:
        return (ADMIT_DROP, ROUTE_EVAL_QUARANTINE)
    if not lang_match or is_semantic_dup or base_tier <= 0:
        return (ADMIT_DROP, ROUTE_REJECT)
    if base_tier >= 2:
        return (ADMIT_KEEP_PRIORITY, ROUTE_TRAIN_MAIN)
    return (ADMIT_KEEP_NORMAL, ROUTE_TRAIN_MAIN)
