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



/// Length-only bin assignment.
///
/// "strategy": 0 = obfd, 1 = bfd, 2 = ffd. On success writes the bin index of
/// every input item to "out_bin" (items of length 0 get "u32::MAX"), writes the
/// number of bins to "out_bins_count", and returns 0. Returns -1 for invalid
/// arguments or unsupported input, and -2 for a null pointer.
///
/// # Safety
/// "lengths" must point to "n" readable "u32" values, "out_bin" to "n" writable
/// "u32" values, and "out_bins_count" to one writable "usize".
#[no_mangle]
pub unsafe extern "C" fn shardmill_pack_lengths(
    lengths: *const u32,
    n: usize,
    seq_len: usize,
    strategy: i32,
    out_bin: *mut u32,
    out_bins_count: *mut usize,
) -> i32 {
    use crate::packing::{pack_lengths, Strategy};
    if out_bins_count.is_null() || (n > 0 && (lengths.is_null() || out_bin.is_null())) {
        return -2;
    }
    let strat = match strategy {
        0 => Strategy::OptimizedBestFitDecreasing,
        1 => Strategy::BestFitDecreasing,
        2 => Strategy::FirstFitDecreasing,
        _ => return -1,
    };
    let lens: Vec<usize> = if n == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(lengths, n).iter().map(|&v| v as usize).collect()
    };
    let bins = match pack_lengths(&lens, seq_len, strat) {
        Ok(b) => b,
        Err(_) => return -1,
    };
    if n > 0 {
        let out = std::slice::from_raw_parts_mut(out_bin, n);
        out.fill(u32::MAX);
        for (b, members) in bins.iter().enumerate() {
            for &i in members {
                out[i] = b as u32;
            }
        }
    }
    *out_bins_count = bins.len();
    0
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
