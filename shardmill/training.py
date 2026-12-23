# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Training-loop efficiency: curriculum sampling, token-budget batching, stability watchdog, and checkpointable streams.

Zero mandatory heavy dependencies (pure Python stdlib); optional NumPy / PyTorch hooks
activate automatically when installed.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import policy
from .packing import PackedBlock


@dataclass(frozen=True)
class StepDecision:
    """Per-step curriculum & stability decision."""

    step: int
    sample_weight: int
    clip_mode: int
    should_skip: bool
    lr_scale: float
    loss_ratio: float
    loss_bucket: int
    grad_bucket: int
    mad_zscore: float
    reason: str


@dataclass
class StabilityConfig:
    """Configuration for rolling-median/MAD stability watchdog + SCRAWL curriculum gate."""

    window_size: int = 32
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    online_filter: bool = True
    mad_spike_threshold: float = 4.5
    lr_backoff_factor: float = 0.5
    lr_recovery_rate: float = 1.05
    min_lr_scale: float = 0.125


class StabilityWatchdog:
    """Loss-spike & grad-norm anomaly detector wired to SCRAWL curriculum_gate.

    Combines robust rolling median/MAD drift detection (KEYSTONE13 / BigFoot pattern)
    with deterministic SCRAWL policy gating (CadenceGate / BUCKSTOP pattern).
    """

    def __init__(self, config: StabilityConfig | None = None) -> None:
        self.config = config or StabilityConfig()
        self._losses: deque[float] = deque(maxlen=self.config.window_size)
        self._lr_scale: float = 1.0
        self._step: int = 0
        self._consecutive_anomalies: int = 0

    @property
    def lr_scale(self) -> float:
        return self._lr_scale

    @property
    def running_median_loss(self) -> float:
        if not self._losses:
            return 1.0
        return float(statistics.median(self._losses))

    def _mad_zscore(self, value: float) -> float:
        if len(self._losses) < 4:
            return 0.0
        med = statistics.median(self._losses)
        deviations = [abs(x - med) for x in self._losses]
        mad = statistics.median(deviations)
        if mad <= 1e-9:
            return 0.0 if abs(value - med) <= 1e-6 else 10.0
        return 0.67448975 * (value - med) / mad

    def observe(self, loss: float, grad_norm: float) -> StepDecision:
        """Evaluate one training step and return curriculum weight, clip mode, and LR scale."""
        self._step += 1
        cfg = self.config

        # Guard against NaN / Inf immediately
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            self._consecutive_anomalies += 1
            self._lr_scale = max(cfg.min_lr_scale, self._lr_scale * cfg.lr_backoff_factor)
            return StepDecision(
                step=self._step,
                sample_weight=policy.WEIGHT_SKIP,
                clip_mode=policy.CLIP_HARD,
                should_skip=True,
                lr_scale=round(self._lr_scale, 6),
                loss_ratio=999.0,
                loss_bucket=3,
                grad_bucket=2,
                mad_zscore=999.0,
                reason="non_finite",
            )

        med = self.running_median_loss if self._losses else max(loss, 1e-6)
        loss_ratio = loss / max(med, 1e-6)
        mad_z = self._mad_zscore(loss)

        loss_b = policy.loss_ratio_bucket(loss_ratio)
        grad_b = policy.grad_norm_bucket(grad_norm, cfg.max_grad_norm)
        in_warmup = 1 if self._step <= cfg.warmup_steps else 0
        online_filter = 1 if cfg.online_filter else 0

        sample_weight, clip_mode = policy.curriculum_gate(
            loss_b, grad_b, in_warmup, online_filter
        )

        # MAD spike escalation outside warmup
        mad_spike = (not in_warmup) and (mad_z >= cfg.mad_spike_threshold) and (grad_b >= 1)
        should_skip = sample_weight == policy.WEIGHT_SKIP or mad_spike

        if should_skip and (grad_b >= 2 or mad_spike):
            self._consecutive_anomalies += 1
            self._lr_scale = max(cfg.min_lr_scale, self._lr_scale * cfg.lr_backoff_factor)
            reason = "mad_spike" if mad_spike else "grad_loss_spike"
        elif should_skip:
            reason = "low_signal_easy_sample"
        else:
            self._consecutive_anomalies = 0
            if self._lr_scale < 1.0:
                self._lr_scale = min(1.0, self._lr_scale * cfg.lr_recovery_rate)
            reason = "high_signal" if sample_weight == policy.WEIGHT_HIGH_SIGNAL else "normal"

        # Only record finite non-spike losses into baseline window so spikes don't poison median
        if not (should_skip and (grad_b >= 2 or mad_spike)):
            self._losses.append(float(loss))

        return StepDecision(
            step=self._step,
            sample_weight=sample_weight,
            clip_mode=clip_mode,
            should_skip=should_skip,
            lr_scale=round(self._lr_scale, 6),
            loss_ratio=round(loss_ratio, 6),
            loss_bucket=loss_b,
            grad_bucket=grad_b,
            mad_zscore=round(mad_z, 6),
            reason=reason,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "losses": list(self._losses),
            "lr_scale": self._lr_scale,
            "step": self._step,
            "consecutive_anomalies": self._consecutive_anomalies,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._losses = deque(
            (float(x) for x in state.get("losses", [])),
            maxlen=self.config.window_size,
        )
        self._lr_scale = float(state.get("lr_scale", 1.0))
        self._step = int(state.get("step", 0))
        self._consecutive_anomalies = int(state.get("consecutive_anomalies", 0))


@dataclass(frozen=True)
class BatchPlan:
    """Adaptive gradient accumulation & token-budget plan."""

    target_tokens_per_step: int
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    effective_tokens_per_step: int
    world_size: int


def compute_grad_accum(
    *,
    target_tokens_per_step: int,
    seq_len: int,
    micro_batch_size: int = 1,
    world_size: int = 1,
) -> BatchPlan:
    """Compute exact gradient accumulation steps to hit a global token budget."""
    if target_tokens_per_step <= 0 or seq_len <= 0 or micro_batch_size <= 0 or world_size <= 0:
        raise ValueError("All batch plan parameters must be positive integers")
    tokens_per_micro = seq_len * micro_batch_size * world_size
    grad_accum = max(1, math.ceil(target_tokens_per_step / tokens_per_micro))
    return BatchPlan(
        target_tokens_per_step=target_tokens_per_step,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum,
        effective_tokens_per_step=grad_accum * tokens_per_micro,
        world_size=world_size,
    )


class TokenBudgetBatcher:
    """Groups PackedBlocks into micro-batches respecting a token budget."""

    def __init__(self, max_tokens_per_batch: int) -> None:
        if max_tokens_per_batch <= 0:
            raise ValueError("max_tokens_per_batch must be > 0")
        self.max_tokens_per_batch = max_tokens_per_batch

    def batch(self, blocks: Sequence[PackedBlock]) -> Iterator[list[PackedBlock]]:
        current: list[PackedBlock] = []
        current_tokens = 0
        for blk in blocks:
            blk_tokens = blk.seq_len
            if current and current_tokens + blk_tokens > self.max_tokens_per_batch:
                yield current
                current = []
                current_tokens = 0
            current.append(blk)
            current_tokens += blk_tokens
        if current:
            yield current


class CurriculumSampler:
    """Difficulty/loss-aware deterministic sampler over packed blocks."""

    def __init__(
        self,
        blocks: Sequence[PackedBlock],
        difficulties: Sequence[float] | None = None,
    ) -> None:
        self._blocks = list(blocks)
        if difficulties is not None:
            if len(difficulties) != len(self._blocks):
                raise ValueError("difficulties length must match blocks length")
            self._difficulties = [float(d) for d in difficulties]
        else:
            # Default proxy: unique-token density (higher = richer/harder)
            self._difficulties = [
                (len(set(b.tokens[: b.real_tokens])) / max(b.real_tokens, 1))
                for b in self._blocks
            ]

    def ordered_indices(self, mode: str = "easy_to_hard") -> list[int]:
        """Return deterministic block indices ordered by curriculum schedule."""
        indexed = list(enumerate(self._difficulties))
        if mode == "easy_to_hard":
            indexed.sort(key=lambda x: (x[1], x[0]))
        elif mode == "hard_to_easy":
            indexed.sort(key=lambda x: (-x[1], x[0]))
        elif mode == "high_signal_first":
            # Prefer mid-high difficulty (around 0.65) before extremes
            indexed.sort(key=lambda x: (abs(x[1] - 0.65), x[0]))
        else:
            raise ValueError(f"Unknown curriculum mode: {mode}")
        return [i for i, _ in indexed]

    def iter_blocks(self, mode: str = "easy_to_hard") -> Iterator[PackedBlock]:
        for idx in self.ordered_indices(mode=mode):
            yield self._blocks[idx]


class ShardStream:
    """Deterministic, checkpointable stream over packed training blocks."""

    def __init__(self, blocks: Sequence[PackedBlock], *, epoch: int = 0, cursor: int = 0) -> None:
        self._blocks = list(blocks)
        self.epoch = epoch
        self.cursor = cursor

    def __len__(self) -> int:
        return len(self._blocks)

    def remaining(self) -> int:
        return max(0, len(self._blocks) - self.cursor)

    def next_block(self) -> PackedBlock | None:
        if self.cursor >= len(self._blocks):
            return None
        blk = self._blocks[self.cursor]
        self.cursor += 1
        return blk

    def next_batch(self, batch_size: int) -> list[PackedBlock]:
        out: list[PackedBlock] = []
        for _ in range(batch_size):
            blk = self.next_block()
            if blk is None:
                break
            out.append(blk)
        return out

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "cursor": self.cursor, "total": len(self._blocks)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.cursor = int(state.get("cursor", 0))

    def to_numpy_batch(self, batch: Sequence[PackedBlock]) -> dict[str, Any]:
        """Optional NumPy hook: stack a batch of PackedBlocks into ndarray dict."""
        import numpy as np  # type: ignore[import-not-found]

        return {
            "input_ids": np.asarray([b.tokens for b in batch], dtype=np.int64),
            "doc_ids": np.asarray([b.doc_ids for b in batch], dtype=np.int32),
            "loss_mask": np.asarray([b.loss_mask for b in batch], dtype=np.int8),
        }

    def to_torch_batch(self, batch: Sequence[PackedBlock]) -> dict[str, Any]:
        """Optional PyTorch hook: stack a batch of PackedBlocks into tensor dict."""
        import torch  # type: ignore[import-not-found]

        return {
            "input_ids": torch.tensor([b.tokens for b in batch], dtype=torch.long),
            "doc_ids": torch.tensor([b.doc_ids for b in batch], dtype=torch.int32),
            "loss_mask": torch.tensor([b.loss_mask for b in batch], dtype=torch.bool),
        }


@dataclass
class TrainingTelemetry:
    """Measured step health and compute-efficiency metrics for a training run."""

    steps_total: int = 0
    steps_executed: int = 0
    steps_skipped: int = 0
    high_signal_steps: int = 0
    tokens_real: int = 0
    tokens_capacity: int = 0
    naive_capacity: int = 0
    lr_backoffs: int = 0
    decisions: list[StepDecision] = field(default_factory=list)

    @property
    def effective_token_utilization_pct(self) -> float:
        return (100.0 * self.tokens_real / self.tokens_capacity) if self.tokens_capacity else 0.0

    @property
    def wasted_flop_reduction_pct(self) -> float:
        """Percent reduction in padding-wasted FLOPs vs naive padded training."""
        naive_waste = max(0, self.naive_capacity - self.tokens_real)
        packed_waste = max(0, self.tokens_capacity - self.tokens_real)
        if naive_waste == 0:
            return 0.0
        return 100.0 * (naive_waste - packed_waste) / naive_waste


def simulate_training_loop(
    blocks: Sequence[PackedBlock],
    *,
    loss_fn: Callable[[int, PackedBlock], tuple[float, float]] | None = None,
    stability_config: StabilityConfig | None = None,
    naive_blocks_equiv: int | None = None,
) -> TrainingTelemetry:
    """Run a deterministic simulated training loop over packed blocks with watchdog telemetry."""
    watchdog = StabilityWatchdog(stability_config)
    telemetry = TrainingTelemetry()
    prev_lr = watchdog.lr_scale

    for idx, blk in enumerate(blocks):
        if loss_fn is not None:
            loss, grad_norm = loss_fn(idx, blk)
        else:
            # Deterministic synthetic decay curve with realistic variance
            base = 3.2 * math.exp(-idx / max(len(blocks), 1) * 0.8) + 1.1
            jitter = 0.08 * math.sin(idx * 1.7)
            loss = max(0.2, base + jitter)
            grad_norm = 0.75 + 0.15 * abs(math.cos(idx * 0.9))

        decision = watchdog.observe(loss, grad_norm)
        telemetry.steps_total += 1
        telemetry.decisions.append(decision)
        if decision.lr_scale < prev_lr:
            telemetry.lr_backoffs += 1
        prev_lr = decision.lr_scale

        if decision.should_skip:
            telemetry.steps_skipped += 1
            continue

        telemetry.steps_executed += 1
        if decision.sample_weight == policy.WEIGHT_HIGH_SIGNAL:
            telemetry.high_signal_steps += 1
        telemetry.tokens_real += blk.real_tokens
        telemetry.tokens_capacity += blk.seq_len

    if naive_blocks_equiv is not None and blocks:
        telemetry.naive_capacity = naive_blocks_equiv * blocks[0].seq_len
    else:
        telemetry.naive_capacity = telemetry.tokens_capacity

    return telemetry
