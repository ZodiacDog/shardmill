// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic SCRAWL v1.5.0-parity policy gates for shardmill.
//!
//! Exact 1:1 parity with:
//! - `scrawl/curation_gate.scrawl`
//! - `scrawl/pack_policy.scrawl`
//! - `scrawl/curriculum_gate.scrawl`
//! - `shardmill/policy.py`

// Curation decisions & tiers
pub const DECISION_DROP: i32 = 0;
pub const DECISION_KEEP: i32 = 1;

pub const TIER_REJECT: i32 = 0;
pub const TIER_STANDARD: i32 = 1;
pub const TIER_HIGH_SIGNAL: i32 = 2;

// Pack actions
pub const PACK_SKIP: i32 = 0;
pub const PACK_BFD: i32 = 1;
pub const PACK_SPLIT_AND_PACK: i32 = 2;
pub const PACK_ISOLATE_BLOCK: i32 = 3;

// Curriculum sample weights & clip modes
pub const WEIGHT_SKIP: i32 = 0;
pub const WEIGHT_NORMAL: i32 = 1;
pub const WEIGHT_HIGH_SIGNAL: i32 = 2;

pub const CLIP_NONE: i32 = 0;
pub const CLIP_SOFT: i32 = 1;
pub const CLIP_HARD: i32 = 2;

/// Map document character length to SCRAWL bucket 0..3.
pub fn length_bucket(char_count: usize, min_chars: usize) -> i32 {
    if char_count < min_chars {
        0
    } else if char_count < 200 {
        1
    } else if char_count < 2000 {
        2
    } else {
        3
    }
}

/// Map normalized quality score in [0, 1] to SCRAWL bucket 0..3.
pub fn quality_bucket(score: f64) -> i32 {
    if score < 0.30 {
        0
    } else if score < 0.55 {
        1
    } else if score < 0.78 {
        2
    } else {
        3
    }
}

/// Map tokenized sequence length to SCRAWL class 0..3.
pub fn seq_len_class(token_count: usize, context_len: usize, min_tokens: usize) -> i32 {
    if token_count < min_tokens {
        return 0;
    }
    let short_cut = (min_tokens + 1).max(context_len / 4);
    if token_count < short_cut {
        1
    } else if token_count <= context_len {
        2
    } else {
        3
    }
}

/// Map bin utilization ratio in [0, 1] to SCRAWL bucket 0..2.
pub fn bin_util_bucket(utilization: f64) -> i32 {
    if utilization < 0.50 {
        0
    } else if utilization < 0.85 {
        1
    } else {
        2
    }
}

/// Map (sample_loss / running_median_loss) to SCRAWL bucket 0..3.
pub fn loss_ratio_bucket(loss_ratio: f64) -> i32 {
    if loss_ratio < 0.65 {
        0
    } else if loss_ratio < 1.35 {
        1
    } else if loss_ratio < 2.50 {
        2
    } else {
        3
    }
}

/// Map gradient L2 norm to SCRAWL bucket 0..2.
pub fn grad_norm_bucket(grad_norm: f64, max_grad_norm: f64) -> i32 {
    if max_grad_norm <= 0.0 || grad_norm <= max_grad_norm {
        0
    } else if grad_norm <= 2.0 * max_grad_norm {
        1
    } else {
        2
    }
}

/// Return `(decision, tier)` matching `scrawl/curation_gate.scrawl`.
pub fn curation_gate(len_b: i32, qual_b: i32, is_boilerplate: i32, is_duplicate: i32) -> (i32, i32) {
    if is_duplicate != 0 || len_b <= 0 {
        return (DECISION_DROP, TIER_REJECT);
    }
    if is_boilerplate != 0 {
        if qual_b >= 3 && len_b >= 2 {
            return (DECISION_KEEP, TIER_STANDARD);
        }
        return (DECISION_DROP, TIER_REJECT);
    }
    if qual_b <= 0 {
        return (DECISION_DROP, TIER_REJECT);
    }
    if qual_b == 1 {
        if len_b >= 2 {
            return (DECISION_KEEP, TIER_STANDARD);
        }
        return (DECISION_DROP, TIER_REJECT);
    }
    if qual_b == 2 {
        if len_b >= 3 {
            return (DECISION_KEEP, TIER_HIGH_SIGNAL);
        }
        return (DECISION_KEEP, TIER_STANDARD);
    }
    // qual_b >= 3
    if len_b >= 2 {
        (DECISION_KEEP, TIER_HIGH_SIGNAL)
    } else {
        (DECISION_KEEP, TIER_STANDARD)
    }
}

/// Return `(pack_action, flush_shard)` matching `scrawl/pack_policy.scrawl`.
pub fn pack_policy(len_cls: i32, util_b: i32, boundary_mode: i32, shard_near_full: i32) -> (i32, i32) {
    let mut flush = i32::from(shard_near_full != 0);
    if len_cls <= 0 {
        return (PACK_SKIP, flush);
    }
    if len_cls >= 3 {
        if util_b >= 2 {
            flush = 1;
        }
        return (PACK_SPLIT_AND_PACK, flush);
    }
    if boundary_mode != 0 {
        return (PACK_ISOLATE_BLOCK, flush);
    }
    (PACK_BFD, flush)
}

/// Return `(sample_weight, clip_mode)` matching `scrawl/curriculum_gate.scrawl`.
pub fn curriculum_gate(loss_b: i32, grad_b: i32, in_warmup: i32, online_filter: i32) -> (i32, i32) {
    let clip_mode = if grad_b >= 2 {
        CLIP_HARD
    } else if grad_b == 1 {
        CLIP_SOFT
    } else {
        CLIP_NONE
    };

    if grad_b >= 2 && loss_b >= 3 {
        return (WEIGHT_SKIP, clip_mode);
    }
    if in_warmup != 0 || online_filter == 0 {
        return (WEIGHT_NORMAL, clip_mode);
    }
    if loss_b <= 0 {
        return (WEIGHT_SKIP, clip_mode);
    }
    if loss_b == 2 {
        return (WEIGHT_HIGH_SIGNAL, clip_mode);
    }
    (WEIGHT_NORMAL, clip_mode)
}


pub const ADMIT_DROP: i32 = 0;
pub const ADMIT_KEEP_NORMAL: i32 = 1;
pub const ADMIT_KEEP_PRIORITY: i32 = 2;

pub const ROUTE_REJECT: i32 = 0;
pub const ROUTE_TRAIN_MAIN: i32 = 1;
pub const ROUTE_EVAL_QUARANTINE: i32 = 2;

/// Return "(admission_action, route)" matching "scrawl/admission_v2_gate.scrawl".
pub fn admission_v2_gate(
    lang_match: i32,
    is_contaminated: i32,
    is_semantic_dup: i32,
    base_tier: i32,
) -> (i32, i32) {
    if is_contaminated != 0 {
        return (ADMIT_DROP, ROUTE_EVAL_QUARANTINE);
    }
    if lang_match == 0 || is_semantic_dup != 0 || base_tier <= 0 {
        return (ADMIT_DROP, ROUTE_REJECT);
    }
    if base_tier >= 2 {
        return (ADMIT_KEEP_PRIORITY, ROUTE_TRAIN_MAIN);
    }
    (ADMIT_KEEP_NORMAL, ROUTE_TRAIN_MAIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buckets() {
        assert_eq!(length_bucket(0, 32), 0);
        assert_eq!(length_bucket(31, 32), 0);
        assert_eq!(length_bucket(32, 32), 1);
        assert_eq!(length_bucket(199, 32), 1);
        assert_eq!(length_bucket(200, 32), 2);
        assert_eq!(length_bucket(1999, 32), 2);
        assert_eq!(length_bucket(2000, 32), 3);

        assert_eq!(quality_bucket(0.0), 0);
        assert_eq!(quality_bucket(0.299), 0);
        assert_eq!(quality_bucket(0.30), 1);
        assert_eq!(quality_bucket(0.55), 2);
        assert_eq!(quality_bucket(0.78), 3);

        assert_eq!(seq_len_class(3, 2048, 4), 0);
        assert_eq!(seq_len_class(4, 2048, 4), 1);
        assert_eq!(seq_len_class(512, 2048, 4), 2);
        assert_eq!(seq_len_class(2048, 2048, 4), 2);
        assert_eq!(seq_len_class(2049, 2048, 4), 3);

        assert_eq!(bin_util_bucket(0.49), 0);
        assert_eq!(bin_util_bucket(0.50), 1);
        assert_eq!(bin_util_bucket(0.85), 2);

        assert_eq!(loss_ratio_bucket(0.5), 0);
        assert_eq!(loss_ratio_bucket(1.0), 1);
        assert_eq!(loss_ratio_bucket(2.0), 2);
        assert_eq!(loss_ratio_bucket(3.0), 3);

        assert_eq!(grad_norm_bucket(0.5, 1.0), 0);
        assert_eq!(grad_norm_bucket(1.5, 1.0), 1);
        assert_eq!(grad_norm_bucket(2.5, 1.0), 2);
        assert_eq!(grad_norm_bucket(10.0, 0.0), 0);
    }

    #[test]
    fn test_curation_gate_key_cases() {
        // Duplicates always dropped
        assert_eq!(curation_gate(3, 3, 0, 1), (DECISION_DROP, TIER_REJECT));
        // Too short always dropped
        assert_eq!(curation_gate(0, 3, 0, 0), (DECISION_DROP, TIER_REJECT));
        // Boilerplate rescued only if qual_b >= 3 and len_b >= 2 -> STANDARD
        assert_eq!(curation_gate(2, 3, 1, 0), (DECISION_KEEP, TIER_STANDARD));
        assert_eq!(curation_gate(1, 3, 1, 0), (DECISION_DROP, TIER_REJECT));
        assert_eq!(curation_gate(3, 2, 1, 0), (DECISION_DROP, TIER_REJECT));
        // Clean high-signal cases
        assert_eq!(curation_gate(2, 3, 0, 0), (DECISION_KEEP, TIER_HIGH_SIGNAL));
        assert_eq!(curation_gate(3, 2, 0, 0), (DECISION_KEEP, TIER_HIGH_SIGNAL));
        assert_eq!(curation_gate(1, 3, 0, 0), (DECISION_KEEP, TIER_STANDARD));
        assert_eq!(curation_gate(2, 1, 0, 0), (DECISION_KEEP, TIER_STANDARD));
        assert_eq!(curation_gate(1, 1, 0, 0), (DECISION_DROP, TIER_REJECT));
    }

    #[test]
    fn test_pack_policy_key_cases() {
        assert_eq!(pack_policy(0, 0, 0, 0), (PACK_SKIP, 0));
        assert_eq!(pack_policy(0, 2, 1, 1), (PACK_SKIP, 1));
        assert_eq!(pack_policy(3, 2, 0, 0), (PACK_SPLIT_AND_PACK, 1));
        assert_eq!(pack_policy(3, 1, 0, 0), (PACK_SPLIT_AND_PACK, 0));
        assert_eq!(pack_policy(2, 0, 1, 0), (PACK_ISOLATE_BLOCK, 0));
        assert_eq!(pack_policy(1, 1, 0, 0), (PACK_BFD, 0));
    }

    #[test]
    fn test_curriculum_gate_key_cases() {
        assert_eq!(curriculum_gate(3, 2, 1, 0), (WEIGHT_SKIP, CLIP_HARD));
        assert_eq!(curriculum_gate(0, 0, 1, 1), (WEIGHT_NORMAL, CLIP_NONE));
        assert_eq!(curriculum_gate(0, 0, 0, 0), (WEIGHT_NORMAL, CLIP_NONE));
        assert_eq!(curriculum_gate(0, 1, 0, 1), (WEIGHT_SKIP, CLIP_SOFT));
        assert_eq!(curriculum_gate(2, 0, 0, 1), (WEIGHT_HIGH_SIGNAL, CLIP_NONE));
        assert_eq!(curriculum_gate(1, 2, 0, 1), (WEIGHT_NORMAL, CLIP_HARD));
    }
}
