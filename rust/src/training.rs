// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Training-loop efficiency helpers in Rust matching \`shardmill/training.py\`:
//! stability watchdog wired to SCRAWL curriculum_gate, token-budget batching,
//! adaptive gradient accumulation, curriculum sampler, and loop simulator.

use crate::packing::PackedBlock;
use crate::policy::{self, CLIP_HARD, WEIGHT_HIGH_SIGNAL, WEIGHT_SKIP};
use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq)]
pub struct StepDecision {
    pub step: usize,
    pub sample_weight: i32,
    pub clip_mode: i32,
    pub should_skip: bool,
    pub lr_scale: f64,
    pub loss_ratio: f64,
    pub loss_bucket: i32,
    pub grad_bucket: i32,
    pub mad_zscore: f64,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct StabilityConfig {
    pub window_size: usize,
    pub warmup_steps: usize,
    pub max_grad_norm: f64,
    pub online_filter: bool,
    pub mad_spike_threshold: f64,
    pub lr_backoff_factor: f64,
    pub lr_recovery_rate: f64,
    pub min_lr_scale: f64,
}

impl Default for StabilityConfig {
    fn default() -> Self {
        Self {
            window_size: 32,
            warmup_steps: 10,
            max_grad_norm: 1.0,
            online_filter: true,
            mad_spike_threshold: 4.5,
            lr_backoff_factor: 0.5,
            lr_recovery_rate: 1.05,
            min_lr_scale: 0.125,
        }
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

#[derive(Debug, Clone)]
pub struct StabilityWatchdog {
    pub config: StabilityConfig,
    losses: VecDeque<f64>,
    lr_scale: f64,
    step: usize,
    consecutive_anomalies: usize,
}

impl StabilityWatchdog {
    pub fn new(config: StabilityConfig) -> Self {
        Self {
            losses: VecDeque::with_capacity(config.window_size),
            config,
            lr_scale: 1.0,
            step: 0,
            consecutive_anomalies: 0,
        }
    }

    pub fn lr_scale(&self) -> f64 {
        self.lr_scale
    }

    pub fn running_median_loss(&self) -> f64 {
        if self.losses.is_empty() {
            return 1.0;
        }
        let v: Vec<f64> = self.losses.iter().copied().collect();
        median(&v)
    }

    fn mad_zscore(&self, value: f64) -> f64 {
        if self.losses.len() < 4 {
            return 0.0;
        }
        let v: Vec<f64> = self.losses.iter().copied().collect();
        let med = median(&v);
        let devs: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
        let mad = median(&devs);
        if mad <= 1e-9 {
            return if (value - med).abs() <= 1e-6 { 0.0 } else { 10.0 };
        }
        0.67448975 * (value - med) / mad
    }

    pub fn observe(&mut self, loss: f64, grad_norm: f64) -> StepDecision {
        self.step += 1;
        let cfg = &self.config;
        if !loss.is_finite() || !grad_norm.is_finite() {
            self.consecutive_anomalies += 1;
            self.lr_scale = (self.lr_scale * cfg.lr_backoff_factor).max(cfg.min_lr_scale);
            return StepDecision {
                step: self.step,
                sample_weight: WEIGHT_SKIP,
                clip_mode: CLIP_HARD,
                should_skip: true,
                lr_scale: round6(self.lr_scale),
                loss_ratio: 999.0,
                loss_bucket: 3,
                grad_bucket: 2,
                mad_zscore: 999.0,
                reason: "non_finite".to_string(),
            };
        }

        let med = if self.losses.is_empty() {
            loss.max(1e-6)
        } else {
            self.running_median_loss()
        };
        let loss_ratio = loss / med.max(1e-6);
        let mad_z = self.mad_zscore(loss);

        let loss_b = policy::loss_ratio_bucket(loss_ratio);
        let grad_b = policy::grad_norm_bucket(grad_norm, cfg.max_grad_norm);
        let in_warmup = if self.step <= cfg.warmup_steps { 1 } else { 0 };
        let online_filter = if cfg.online_filter { 1 } else { 0 };

        let (sample_weight, clip_mode) =
            policy::curriculum_gate(loss_b, grad_b, in_warmup, online_filter);

        let mad_spike = in_warmup == 0 && mad_z >= cfg.mad_spike_threshold && grad_b >= 1;
        let should_skip = sample_weight == WEIGHT_SKIP || mad_spike;

        let reason = if should_skip && (grad_b >= 2 || mad_spike) {
            self.consecutive_anomalies += 1;
            self.lr_scale = (self.lr_scale * cfg.lr_backoff_factor).max(cfg.min_lr_scale);
            if mad_spike { "mad_spike" } else { "grad_loss_spike" }
        } else if should_skip {
            "low_signal_easy_sample"
        } else {
            self.consecutive_anomalies = 0;
            if self.lr_scale < 1.0 {
                self.lr_scale = (self.lr_scale * cfg.lr_recovery_rate).min(1.0);
            }
            if sample_weight == WEIGHT_HIGH_SIGNAL {
                "high_signal"
            } else {
                "normal"
            }
        };

        if !(should_skip && (grad_b >= 2 || mad_spike)) {
            if self.losses.len() == cfg.window_size {
                self.losses.pop_front();
            }
            self.losses.push_back(loss);
        }

        StepDecision {
            step: self.step,
            sample_weight,
            clip_mode,
            should_skip,
            lr_scale: round6(self.lr_scale),
            loss_ratio: round6(loss_ratio),
            loss_bucket: loss_b,
            grad_bucket: grad_b,
            mad_zscore: round6(mad_z),
            reason: reason.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    pub target_tokens_per_step: usize,
    pub seq_len: usize,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub effective_tokens_per_step: usize,
    pub world_size: usize,
}

pub fn compute_grad_accum(
    target_tokens_per_step: usize,
    seq_len: usize,
    micro_batch_size: usize,
    world_size: usize,
) -> Result<BatchPlan, String> {
    if target_tokens_per_step == 0 || seq_len == 0 || micro_batch_size == 0 || world_size == 0 {
        return Err("All batch plan parameters must be positive integers".to_string());
    }
    let tokens_per_micro = seq_len * micro_batch_size * world_size;
    let grad_accum = target_tokens_per_step.div_ceil(tokens_per_micro).max(1);
    Ok(BatchPlan {
        target_tokens_per_step,
        seq_len,
        micro_batch_size,
        grad_accum_steps: grad_accum,
        effective_tokens_per_step: grad_accum * tokens_per_micro,
        world_size,
    })
}

/// Group PackedBlocks into batches whose real_tokens meet a target token budget.
pub fn batch_by_token_budget(blocks: &[PackedBlock], token_budget: usize) -> Vec<Vec<PackedBlock>> {
    if token_budget == 0 || blocks.is_empty() {
        return Vec::new();
    }
    let mut batches = Vec::new();
    let mut cur = Vec::new();
    let mut cur_tokens = 0usize;
    for b in blocks {
        cur.push(b.clone());
        cur_tokens += b.real_tokens;
        if cur_tokens >= token_budget {
            batches.push(std::mem::take(&mut cur));
            cur_tokens = 0;
        }
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

#[derive(Debug, Clone, Default)]
pub struct TrainingTelemetry {
    pub steps_total: usize,
    pub steps_executed: usize,
    pub steps_skipped: usize,
    pub high_signal_steps: usize,
    pub spike_events: usize,
    pub real_tokens_consumed: usize,
    pub effective_tokens_trained: usize,
    pub final_lr_scale: f64,
}

/// Deterministic offline training-loop simulator for verifying watchdog + token budget behavior.
pub fn simulate_training_loop(
    blocks: &[PackedBlock],
    losses: &[f64],
    grad_norms: &[f64],
    cfg: StabilityConfig,
) -> TrainingTelemetry {
    let mut wd = StabilityWatchdog::new(cfg);
    let mut tel = TrainingTelemetry::default();
    let steps = blocks.len().min(losses.len()).min(grad_norms.len());
    for i in 0..steps {
        let dec = wd.observe(losses[i], grad_norms[i]);
        tel.steps_total += 1;
        tel.real_tokens_consumed += blocks[i].real_tokens;
        if dec.should_skip {
            tel.steps_skipped += 1;
            if dec.reason == "mad_spike" || dec.reason == "grad_loss_spike" || dec.reason == "non_finite" {
                tel.spike_events += 1;
            }
        } else {
            tel.steps_executed += 1;
            tel.effective_tokens_trained += blocks[i].real_tokens;
            if dec.sample_weight == WEIGHT_HIGH_SIGNAL {
                tel.high_signal_steps += 1;
            }
        }
    }
    tel.final_lr_scale = round6(wd.lr_scale());
    tel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::{pack_sequences, PackOptions};

    #[test]
    fn test_grad_accum_and_watchdog_and_sim() {
        let plan = compute_grad_accum(524_288, 2048, 4, 2).unwrap();
        assert_eq!(plan.grad_accum_steps, 32);
        assert_eq!(plan.effective_tokens_per_step, 524_288);

        let seqs: Vec<Vec<u32>> = (0..16).map(|i| vec![10 + i; 32]).collect();
        let packed = pack_sequences(
            &seqs,
            &PackOptions {
                seq_len: 32,
                ..Default::default()
            },
        )
        .unwrap();
        let mut losses = vec![2.5; 16];
        let mut grads = vec![0.8; 16];
        losses[12] = 15.0;
        grads[12] = 5.0;
        let tel = simulate_training_loop(&packed.blocks, &losses, &grads, StabilityConfig::default());
        assert_eq!(tel.steps_total, 16);
        assert!(tel.spike_events >= 1);
        assert!(tel.final_lr_scale < 1.0);
    }
}
