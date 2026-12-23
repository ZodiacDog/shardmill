// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! C-ABI exports for the "cdylib" build.
//!
//! Each gate returns its two outputs packed into one "i32":
//! "primary | (secondary << 8)".

use crate::policy;

/// Pack "(primary, secondary)" into a single "i32".
pub fn pack_pair(primary: i32, secondary: i32) -> i32 {
    (primary & 0xff) | ((secondary & 0xff) << 8)
}

/// Unpack a value produced by "pack_pair".
pub fn unpack_pair(v: i32) -> (i32, i32) {
    (v & 0xff, (v >> 8) & 0xff)
}

/// Curation gate. Returns "decision | (tier << 8)".
#[no_mangle]
pub extern "C" fn shardmill_curation_gate(
    len_b: i32,
    qual_b: i32,
    is_boilerplate: i32,
    is_duplicate: i32,
) -> i32 {
    let (d, t) = policy::curation_gate(len_b, qual_b, is_boilerplate, is_duplicate);
    pack_pair(d, t)
}

/// Pack policy. Returns "pack_action | (flush_shard << 8)".
#[no_mangle]
pub extern "C" fn shardmill_pack_policy(
    len_cls: i32,
    util_b: i32,
    boundary_mode: i32,
    shard_near_full: i32,
) -> i32 {
    let (a, f) = policy::pack_policy(len_cls, util_b, boundary_mode, shard_near_full);
    pack_pair(a, f)
}

/// Curriculum gate. Returns "sample_weight | (clip_mode << 8)".
#[no_mangle]
pub extern "C" fn shardmill_curriculum_gate(
    loss_b: i32,
    grad_b: i32,
    in_warmup: i32,
    online_filter: i32,
) -> i32 {
    let (w, c) = policy::curriculum_gate(loss_b, grad_b, in_warmup, online_filter);
    pack_pair(w, c)
}


/// Admission v2 gate. Returns "admission_action | (route << 8)".
#[no_mangle]
pub extern "C" fn shardmill_admission_v2_gate(
    lang_match: i32,
    is_contaminated: i32,
    is_semantic_dup: i32,
    base_tier: i32,
) -> i32 {
    let (a, r) = policy::admission_v2_gate(lang_match, is_contaminated, is_semantic_dup, base_tier);
    pack_pair(a, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_matches_policy_exhaustively() {
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..2 {
                    for d in 0..2 {
                        assert_eq!(
                            unpack_pair(shardmill_curation_gate(a, b, c, d)),
                            policy::curation_gate(a, b, c, d)
                        );
                        assert_eq!(
                            unpack_pair(shardmill_pack_policy(a, b, c, d)),
                            policy::pack_policy(a, b, c, d)
                        );
                        assert_eq!(
                            unpack_pair(shardmill_curriculum_gate(a, b, c, d)),
                            policy::curriculum_gate(a, b, c, d)
                        );
                    }
                }
            }
        }
    }
}
