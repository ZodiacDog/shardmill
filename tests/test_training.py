# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Training-loop efficiency: curriculum sampling, token-budget micro-batching, adaptive gradient
accumulation, StabilityWatchdog, checkpointable ShardStream resume, and TrainingTelemetry."""

from __future__ import annotations

import json
import math
import random

import pytest

from shardmill import policy
from shardmill.packing import PackedBlock, pack_sequences
from shardmill.training import (
    CurriculumSampler,
    ShardStream,
    StabilityConfig,
    StabilityWatchdog,
    TokenBudgetBatcher,
    TrainingTelemetry,
    compute_grad_accum,
    simulate_training_loop,
)


def seq(doc: int, n: int) -> list[int]:
    return [100 * (doc + 1) + i for i in range(n)]


def blocks(n: int = 40, seq_len: int = 32) -> list[PackedBlock]:
    rng = random.Random(1)
    seqs = [seq(i, rng.randint(4, 60)) for i in range(n)]
    return pack_sequences(seqs, seq_len=seq_len).blocks


# ---------------------------------------------------------------------------
# Curriculum sampling
# ---------------------------------------------------------------------------


def _sampler() -> tuple[CurriculumSampler, list[float]]:
    bs = blocks(30)
    difficulties = [0.1, 0.9, 0.65, 0.3, 0.65, 0.5] * (len(bs) // 6) + [0.2] * (len(bs) % 6)
    return CurriculumSampler(bs, difficulties), difficulties


def test_curriculum_easy_to_hard_and_hard_to_easy() -> None:
    s, d = _sampler()
    e2h = s.ordered_indices("easy_to_hard")
    h2e = s.ordered_indices("hard_to_easy")
    assert [d[i] for i in e2h] == sorted(d)
    assert [d[i] for i in h2e] == sorted(d, reverse=True)
    assert sorted(e2h) == list(range(len(d)))
    # stable tie-breaking by index
    ties = [i for i in e2h if d[i] == 0.65]
    assert ties == sorted(ties)


def test_curriculum_high_signal_first_prefers_mid_high() -> None:
    s, d = _sampler()
    order = s.ordered_indices("high_signal_first")
    dists = [abs(d[i] - 0.65) for i in order]
    assert dists == sorted(dists)
    assert d[order[0]] == 0.65


def test_curriculum_unknown_mode() -> None:
    s, _ = _sampler()
    with pytest.raises(ValueError, match="Unknown curriculum mode"):
        s.ordered_indices("random")


def test_curriculum_default_difficulty_proxy_and_iteration() -> None:
    bs = blocks(20)
    s = CurriculumSampler(bs)
    order = s.ordered_indices()
    proxy = [len(set(b.tokens[: b.real_tokens])) / max(b.real_tokens, 1) for b in bs]
    assert [proxy[i] for i in order] == sorted(proxy)
    assert [b.block_id for b in s.iter_blocks("easy_to_hard")] == [bs[i].block_id for i in order]
    assert len(list(s.iter_blocks("hard_to_easy"))) == len(bs)


def test_curriculum_length_mismatch() -> None:
    with pytest.raises(ValueError):
        CurriculumSampler(blocks(5), [0.1])


def test_curriculum_gate_drives_watchdog_weights() -> None:
    """Watchdog sample weights/clip modes must equal the SCRAWL-parity curriculum_gate."""
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=2))
    script = [(2.0, 0.5)] * 6 + [(2.0, 0.5), (0.5, 0.5), (3.6, 0.8), (2.0, 1.5), (2.0, 0.5)]
    for loss, grad in script:
        step_before = wd.state_dict()["step"]
        losses_before = list(wd.state_dict()["losses"])
        med = wd.running_median_loss if losses_before else max(loss, 1e-6)
        dec = wd.observe(loss, grad)
        loss_b = policy.loss_ratio_bucket(loss / max(med, 1e-6))
        grad_b = policy.grad_norm_bucket(grad, 1.0)
        in_warmup = 1 if step_before + 1 <= 2 else 0
        w, c = policy.curriculum_gate(loss_b, grad_b, in_warmup, 1)
        assert (dec.sample_weight, dec.clip_mode) == (w, c)
        assert (dec.loss_bucket, dec.grad_bucket) == (loss_b, grad_b)


# ---------------------------------------------------------------------------
# Token-budget batching & gradient accumulation
# ---------------------------------------------------------------------------


def test_compute_grad_accum_exact() -> None:
    plan = compute_grad_accum(target_tokens_per_step=65536, seq_len=2048, micro_batch_size=4, world_size=2)
    assert plan.grad_accum_steps == 4
    assert plan.effective_tokens_per_step == 65536
    plan = compute_grad_accum(target_tokens_per_step=10000, seq_len=2048, micro_batch_size=1)
    assert plan.grad_accum_steps == 5  # ceil(10000/2048)
    assert plan.effective_tokens_per_step == 10240
    tiny = compute_grad_accum(target_tokens_per_step=10, seq_len=2048)
    assert tiny.grad_accum_steps == 1


def test_compute_grad_accum_adapts_to_seq_len() -> None:
    a = compute_grad_accum(target_tokens_per_step=32768, seq_len=1024, micro_batch_size=2)
    b = compute_grad_accum(target_tokens_per_step=32768, seq_len=4096, micro_batch_size=2)
    assert a.grad_accum_steps == 16
    assert b.grad_accum_steps == 4
    assert a.effective_tokens_per_step == b.effective_tokens_per_step == 32768


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_tokens_per_step": 0, "seq_len": 8},
        {"target_tokens_per_step": 8, "seq_len": 0},
        {"target_tokens_per_step": 8, "seq_len": 8, "micro_batch_size": 0},
        {"target_tokens_per_step": 8, "seq_len": 8, "world_size": -1},
    ],
)
def test_compute_grad_accum_rejects_non_positive(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        compute_grad_accum(**kwargs)


def test_token_budget_batcher_respects_budget() -> None:
    bs = blocks(50, seq_len=32)
    batcher = TokenBudgetBatcher(32 * 3)
    batches = list(batcher.batch(bs))
    assert [b for batch in batches for b in batch] == bs
    for batch in batches:
        assert sum(b.seq_len for b in batch) <= 96
        assert 1 <= len(batch) <= 3
    assert all(len(batch) == 3 for batch in batches[:-1])


def test_token_budget_batcher_block_larger_than_budget_is_alone() -> None:
    bs = blocks(6, seq_len=64)
    batches = list(TokenBudgetBatcher(16).batch(bs))
    assert all(len(b) == 1 for b in batches)
    assert len(batches) == len(bs)


def test_token_budget_batcher_invalid_and_empty() -> None:
    with pytest.raises(ValueError):
        TokenBudgetBatcher(0)
    assert list(TokenBudgetBatcher(10).batch([])) == []


# ---------------------------------------------------------------------------
# StabilityWatchdog
# ---------------------------------------------------------------------------


def _warm(wd: StabilityWatchdog, n: int = 20, loss: float = 2.0, grad: float = 0.5) -> None:
    for i in range(n):
        wd.observe(loss + 0.01 * math.sin(i), grad)


def test_watchdog_normal_steps() -> None:
    wd = StabilityWatchdog()
    _warm(wd)
    dec = wd.observe(2.0, 0.5)
    assert dec.should_skip is False
    assert dec.lr_scale == 1.0
    assert dec.reason in ("normal", "high_signal")
    assert dec.step == 21


def test_watchdog_warmup_does_not_skip_easy_samples() -> None:
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=5))
    for _ in range(5):
        wd.observe(2.0, 0.5)
    dec = wd.observe(0.1, 0.5)  # very easy sample after warmup -> loss bucket 0 -> skip
    assert dec.loss_bucket == 0
    assert dec.should_skip is True
    assert dec.reason == "low_signal_easy_sample"
    assert dec.lr_scale == 1.0  # easy-sample skip does not back off LR


def test_watchdog_online_filter_disabled() -> None:
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=0, online_filter=False))
    _warm(wd, 10)
    dec = wd.observe(0.05, 0.5)
    assert dec.sample_weight == policy.WEIGHT_NORMAL
    assert dec.should_skip is False


def test_watchdog_grad_loss_spike_skips_and_backs_off() -> None:
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=3))
    _warm(wd)
    dec = wd.observe(8.0, 3.0)  # loss ratio bucket 3, grad bucket 2
    assert dec.loss_bucket == 3 and dec.grad_bucket == 2
    assert dec.should_skip is True
    assert dec.clip_mode == policy.CLIP_HARD
    assert dec.reason in ("grad_loss_spike", "mad_spike")
    assert dec.lr_scale == pytest.approx(0.5)


def test_watchdog_mad_spike_with_elevated_grad() -> None:
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=3))
    _warm(wd, 30)
    dec = wd.observe(3.0, 1.5)  # moderate loss jump, grad bucket 1
    assert dec.mad_zscore >= 4.5
    assert dec.should_skip is True
    assert dec.reason == "mad_spike"
    assert dec.lr_scale == pytest.approx(0.5)


def test_watchdog_non_finite_is_skipped() -> None:
    wd = StabilityWatchdog()
    for bad in (float("nan"), float("inf"), float("-inf")):
        dec = wd.observe(bad, 0.5)
        assert dec.should_skip is True
        assert dec.reason == "non_finite"
        assert dec.clip_mode == policy.CLIP_HARD
    dec = wd.observe(1.0, float("nan"))
    assert dec.reason == "non_finite"


def test_watchdog_backoff_floor_and_recovery() -> None:
    cfg = StabilityConfig(warmup_steps=2, lr_backoff_factor=0.5, lr_recovery_rate=1.05, min_lr_scale=0.125)
    wd = StabilityWatchdog(cfg)
    _warm(wd)
    scales = []
    for _ in range(6):
        scales.append(wd.observe(9.0, 4.0).lr_scale)
    assert scales[:3] == [pytest.approx(0.5), pytest.approx(0.25), pytest.approx(0.125)]
    assert all(s >= 0.125 for s in scales)
    assert scales[-1] == pytest.approx(0.125)
    recovered = []
    for _ in range(80):
        recovered.append(wd.observe(2.0, 0.5).lr_scale)
    assert recovered[0] == pytest.approx(0.125 * 1.05, abs=1e-6)
    assert recovered == sorted(recovered)
    assert recovered[-1] == 1.0
    assert wd.lr_scale == 1.0


def test_watchdog_spike_does_not_poison_median() -> None:
    wd = StabilityWatchdog(StabilityConfig(warmup_steps=2))
    _warm(wd)
    before = wd.running_median_loss
    wd.observe(50.0, 5.0)
    assert wd.running_median_loss == pytest.approx(before)


def test_watchdog_state_dict_checkpoint_resume() -> None:
    script = [(2.0 + 0.05 * math.sin(i), 0.6) for i in range(25)] + [(7.0, 3.5), (2.0, 0.5), (float("nan"), 1.0)]
    a = StabilityWatchdog()
    for loss, grad in script[:15]:
        a.observe(loss, grad)
    ckpt = json.loads(json.dumps(a.state_dict()))
    b = StabilityWatchdog()
    b.load_state_dict(ckpt)
    rest_a = [a.observe(loss, grad) for loss, grad in script[15:]]
    rest_b = [b.observe(loss, grad) for loss, grad in script[15:]]
    assert rest_a == rest_b
    assert a.state_dict() == b.state_dict()


def test_watchdog_window_bounded() -> None:
    wd = StabilityWatchdog(StabilityConfig(window_size=8))
    _warm(wd, 50)
    assert len(wd.state_dict()["losses"]) == 8


# ---------------------------------------------------------------------------
# ShardStream
# ---------------------------------------------------------------------------


def test_shard_stream_iteration_and_batches() -> None:
    bs = blocks(10)
    st = ShardStream(bs)
    assert len(st) == len(bs)
    assert st.remaining() == len(bs)
    first = st.next_batch(4)
    assert first == bs[:4]
    assert st.remaining() == len(bs) - 4
    rest = []
    while (b := st.next_block()) is not None:
        rest.append(b)
    assert first + rest == bs
    assert st.next_block() is None
    assert st.next_batch(3) == []
    assert st.remaining() == 0


def test_shard_stream_exact_resume_from_checkpoint() -> None:
    bs = blocks(25)
    st = ShardStream(bs, epoch=2)
    consumed = st.next_batch(9)
    ckpt = json.loads(json.dumps(st.state_dict()))
    assert ckpt == {"epoch": 2, "cursor": 9, "total": len(bs)}
    uninterrupted = st.next_batch(100)

    resumed = ShardStream(bs)
    resumed.load_state_dict(ckpt)
    assert resumed.epoch == 2
    assert resumed.cursor == 9
    assert resumed.next_batch(100) == uninterrupted
    assert consumed + uninterrupted == bs


def test_shard_stream_numpy_batch() -> None:
    np = pytest.importorskip("numpy")
    bs = blocks(8)[:3]
    out = ShardStream(bs).to_numpy_batch(bs)
    assert out["input_ids"].shape == (3, bs[0].seq_len)
    assert out["input_ids"].dtype == np.int64
    assert out["doc_ids"].tolist() == [b.doc_ids for b in bs]
    assert out["loss_mask"].tolist() == [b.loss_mask for b in bs]


def test_shard_stream_torch_batch() -> None:
    torch = pytest.importorskip("torch")
    bs = blocks(8)[:2]
    out = ShardStream(bs).to_torch_batch(bs)
    assert tuple(out["input_ids"].shape) == (2, bs[0].seq_len)
    assert out["input_ids"].dtype == torch.long


# ---------------------------------------------------------------------------
# Telemetry & simulated loop
# ---------------------------------------------------------------------------


def test_simulate_training_loop_default_is_deterministic() -> None:
    bs = blocks(60)
    a = simulate_training_loop(bs, naive_blocks_equiv=len(bs) * 2)
    b = simulate_training_loop(bs, naive_blocks_equiv=len(bs) * 2)
    assert a.decisions == b.decisions
    assert a.steps_total == len(bs) == a.steps_executed + a.steps_skipped
    assert len(a.decisions) == len(bs)
    assert a.tokens_capacity == a.steps_executed * bs[0].seq_len
    assert a.naive_capacity == 2 * len(bs) * bs[0].seq_len
    assert 0.0 <= a.effective_token_utilization_pct <= 100.0
    # Fewer packed blocks than the naive one-block-per-document layout means less padding waste.
    assert a.tokens_capacity < a.naive_capacity
    assert 0.0 < a.wasted_flop_reduction_pct <= 100.0


def test_simulate_training_loop_counts_spikes() -> None:
    bs = blocks(40)

    def loss_fn(i: int, blk: PackedBlock) -> tuple[float, float]:
        if i in (20, 21):
            return 9.0, 4.0
        return 2.0 + 0.01 * math.sin(i), 0.5

    tel = simulate_training_loop(bs, loss_fn=loss_fn, stability_config=StabilityConfig(warmup_steps=3))
    assert tel.steps_skipped >= 2
    assert tel.lr_backoffs >= 1
    assert tel.decisions[20].should_skip and tel.decisions[21].should_skip
    assert tel.steps_executed + tel.steps_skipped == tel.steps_total == len(bs)
    assert tel.high_signal_steps <= tel.steps_executed


def test_telemetry_metric_formulas() -> None:
    t = TrainingTelemetry(tokens_real=80, tokens_capacity=100, naive_capacity=200)
    assert t.effective_token_utilization_pct == pytest.approx(80.0)
    assert t.wasted_flop_reduction_pct == pytest.approx(100.0 * (120 - 20) / 120)
    empty = TrainingTelemetry()
    assert empty.effective_token_utilization_pct == 0.0
    assert empty.wasted_flop_reduction_pct == 0.0
    none = TrainingTelemetry(tokens_real=50, tokens_capacity=50, naive_capacity=50)
    assert none.wasted_flop_reduction_pct == 0.0


def test_simulate_empty_blocks() -> None:
    tel = simulate_training_loop([])
    assert tel.steps_total == 0
    assert tel.decisions == []
