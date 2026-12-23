// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Zero-waste sequence packing with strict cross-document attention boundary metadata.
//!
//! Exact 1:1 port of "shardmill/packing.py".

use crate::policy::{self, PACK_BFD, PACK_ISOLATE_BLOCK, PACK_SKIP, PACK_SPLIT_AND_PACK};

/// Deterministic hash tokenizer for offline packing and benchmarks.
///
/// Python uses BLAKE2b for this helper; the pure-std Rust build uses FNV-1a 32
/// instead, so token ids differ from Python while staying deterministic.
pub fn simple_tokenize(text: &str, vocab_size: u32, eos_token_id: u32) -> Vec<u32> {
    let chars: Vec<char> = text.chars().collect();
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut toks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if is_word(c) {
            while i < chars.len() && is_word(chars[i]) {
                i += 1;
            }
        } else {
            i += 1;
        }
        let s: String = chars[start..i].iter().collect();
        let mut h: u32 = 0x811c_9dc5;
        for b in s.as_bytes() {
            h ^= *b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        toks.push((h % (vocab_size - 4)) + 4);
    }
    if !toks.is_empty() {
        toks.push(eos_token_id);
    }
    toks
}

/// One fixed-length training block with explicit document-boundary isolation.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedBlock {
    pub block_id: usize,
    pub seq_len: usize,
    pub tokens: Vec<u32>,
    pub doc_ids: Vec<i64>,
    pub cu_seqlens: Vec<usize>,
    pub loss_mask: Vec<u8>,
    pub attention_boundaries: Vec<(usize, usize)>,
    pub real_tokens: usize,
}

impl PackedBlock {
    pub fn padding_tokens(&self) -> usize {
        self.seq_len - self.real_tokens
    }

    pub fn utilization(&self) -> f64 {
        if self.seq_len == 0 {
            0.0
        } else {
            self.real_tokens as f64 / self.seq_len as f64
        }
    }
}

/// Exact packing utilization and padding-waste comparison vs naive padding.
#[derive(Debug, Clone, PartialEq)]
pub struct PackingStats {
    pub seq_len: usize,
    pub blocks_count: usize,
    pub docs_packed: usize,
    pub docs_skipped: usize,
    pub docs_split: usize,
    pub total_tokens: usize,
    pub total_capacity: usize,
    pub padding_tokens: usize,
    pub utilization_pct: f64,
    pub naive_blocks: usize,
    pub naive_padding_tokens: usize,
    pub naive_utilization_pct: f64,
    pub padding_reduction_pct: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackingResult {
    pub blocks: Vec<PackedBlock>,
    pub stats: PackingStats,
}

/// Packing strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    BestFitDecreasing,
    GreedyFit,
}

impl Strategy {
    pub fn parse(s: &str) -> Option<Strategy> {
        match s {
            "best_fit_decreasing" => Some(Strategy::BestFitDecreasing),
            "greedy_fit" => Some(Strategy::GreedyFit),
            _ => None,
        }
    }
}

/// Options for "pack_sequences".
#[derive(Debug, Clone, PartialEq)]
pub struct PackOptions {
    pub seq_len: usize,
    pub strategy: Strategy,
    pub pad_token_id: u32,
    pub min_tokens: usize,
    pub boundary_mode: bool,
    pub mask_first_token_per_doc: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            seq_len: 2048,
            strategy: Strategy::BestFitDecreasing,
            pad_token_id: 0,
            min_tokens: 4,
            boundary_mode: false,
            mask_first_token_per_doc: false,
        }
    }
}

#[derive(Debug, Clone)]
struct Bin {
    segments: Vec<(usize, Vec<u32>)>,
    used: usize,
    isolated: bool,
}

fn round4(x: f64) -> f64 {
    format!("{:.4}", x).parse().unwrap_or(x)
}

fn finalize_bins(bins: &[Bin], seq_len: usize, pad_token_id: u32, mask_first: bool) -> Vec<PackedBlock> {
    let mut blocks = Vec::with_capacity(bins.len());
    for (block_id, b) in bins.iter().enumerate() {
        let mut tokens = Vec::new();
        let mut doc_ids = Vec::new();
        let mut loss_mask = Vec::new();
        let mut cu_seqlens = vec![0usize];
        let mut boundaries = Vec::new();
        let mut offset = 0usize;
        for (doc_idx, seg) in &b.segments {
            let seg_len = seg.len();
            tokens.extend_from_slice(seg);
            doc_ids.extend(std::iter::repeat_n(*doc_idx as i64, seg_len));
            if mask_first && seg_len > 0 {
                loss_mask.push(0);
                loss_mask.extend(std::iter::repeat_n(1u8, seg_len - 1));
            } else {
                loss_mask.extend(std::iter::repeat_n(1u8, seg_len));
            }
            boundaries.push((offset, offset + seg_len));
            offset += seg_len;
            cu_seqlens.push(offset);
        }
        let real_tokens = offset;
        let pad_len = seq_len - real_tokens;
        if pad_len > 0 {
            tokens.extend(std::iter::repeat_n(pad_token_id, pad_len));
            doc_ids.extend(std::iter::repeat_n(-1i64, pad_len));
            loss_mask.extend(std::iter::repeat_n(0u8, pad_len));
        }
        blocks.push(PackedBlock {
            block_id,
            seq_len,
            tokens,
            doc_ids,
            cu_seqlens,
            loss_mask,
            attention_boundaries: boundaries,
            real_tokens,
        });
    }
    blocks
}

/// Pack token sequences into fixed "seq_len" blocks with zero cross-doc leakage.
///
/// Uses the SCRAWL-parity pack policy for skip / split / isolate / BFD decisions.
pub fn pack_sequences(sequences: &[Vec<u32>], opts: &PackOptions) -> Result<PackingResult, String> {
    let seq_len = opts.seq_len;
    if seq_len == 0 {
        return Err("seq_len must be > 0".to_string());
    }
    let mut docs_skipped = 0;
    let mut docs_split = 0;
    let mut docs_packed = 0;
    let mut prepared: Vec<(usize, Vec<u32>, i32)> = Vec::new();

    for (doc_idx, toks) in sequences.iter().enumerate() {
        let len_cls = policy::seq_len_class(toks.len(), seq_len, opts.min_tokens);
        let (action, _) = policy::pack_policy(len_cls, 0, i32::from(opts.boundary_mode), 0);
        if action == PACK_SKIP {
            docs_skipped += 1;
            continue;
        }
        docs_packed += 1;
        if action == PACK_SPLIT_AND_PACK {
            docs_split += 1;
            let mut start = 0;
            while start < toks.len() {
                let end = (start + seq_len).min(toks.len());
                let chunk = &toks[start..end];
                if chunk.len() >= opts.min_tokens || start == 0 {
                    let sub_action = if opts.boundary_mode { PACK_ISOLATE_BLOCK } else { PACK_BFD };
                    prepared.push((doc_idx, chunk.to_vec(), sub_action));
                }
                start += seq_len;
            }
        } else {
            prepared.push((doc_idx, toks.clone(), action));
        }
    }

    if opts.strategy == Strategy::BestFitDecreasing {
        prepared.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
    }

    let mut bins: Vec<Bin> = Vec::new();
    for (doc_idx, seg, action) in &prepared {
        let seg_len = seg.len();
        if *action == PACK_ISOLATE_BLOCK {
            bins.push(Bin {
                segments: vec![(*doc_idx, seg.clone())],
                used: seg_len,
                isolated: true,
            });
            continue;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_rem = seq_len + 1;
        for (i, b) in bins.iter().enumerate() {
            if b.isolated {
                continue;
            }
            let rem = seq_len - b.used;
            if rem >= seg_len {
                if opts.strategy == Strategy::GreedyFit {
                    best_idx = Some(i);
                    break;
                }
                let after = rem - seg_len;
                if after < best_rem {
                    best_rem = after;
                    best_idx = Some(i);
                    if after == 0 {
                        break;
                    }
                }
            }
        }
        match best_idx {
            Some(i) => {
                bins[i].segments.push((*doc_idx, seg.clone()));
                bins[i].used += seg_len;
            }
            None => bins.push(Bin {
                segments: vec![(*doc_idx, seg.clone())],
                used: seg_len,
                isolated: false,
            }),
        }
    }

    let blocks = finalize_bins(&bins, seq_len, opts.pad_token_id, opts.mask_first_token_per_doc);
    let total_tokens: usize = blocks.iter().map(|b| b.real_tokens).sum();
    let total_capacity = blocks.len() * seq_len;
    let padding_tokens = total_capacity - total_tokens;
    let util_pct = if total_capacity > 0 {
        100.0 * total_tokens as f64 / total_capacity as f64
    } else {
        0.0
    };
    let naive_blocks = prepared.len();
    let naive_capacity = naive_blocks * seq_len;
    let naive_padding = naive_capacity - total_tokens;
    let naive_util_pct = if naive_capacity > 0 {
        100.0 * total_tokens as f64 / naive_capacity as f64
    } else {
        0.0
    };
    let pad_reduction_pct = if naive_padding > 0 {
        100.0 * (naive_padding - padding_tokens) as f64 / naive_padding as f64
    } else {
        0.0
    };

    let stats = PackingStats {
        seq_len,
        blocks_count: blocks.len(),
        docs_packed,
        docs_skipped,
        docs_split,
        total_tokens,
        total_capacity,
        padding_tokens,
        utilization_pct: round4(util_pct),
        naive_blocks,
        naive_padding_tokens: naive_padding,
        naive_utilization_pct: round4(naive_util_pct),
        padding_reduction_pct: round4(pad_reduction_pct),
    };
    Ok(PackingResult { blocks, stats })
}

/// Build explicit causal block-diagonal attention mask (1 = attend, 0 = masked).
pub fn build_block_diagonal_mask(block: &PackedBlock) -> Vec<Vec<u8>> {
    let n = block.seq_len;
    let mut mask = vec![vec![0u8; n]; n];
    for &(start, end) in &block.attention_boundaries {
        for (q, row) in mask.iter_mut().enumerate().take(end).skip(start) {
            for cell in row.iter_mut().take(q + 1).skip(start) {
                *cell = 1;
            }
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(n: usize, v: u32) -> Vec<u32> {
        vec![v; n]
    }

    #[test]
    fn test_bfd_packs_and_metadata() {
        let seqs = vec![seq(6, 10), seq(4, 11), seq(2, 12), seq(5, 13), seq(3, 14)];
        let opts = PackOptions {
            seq_len: 10,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        for b in &res.blocks {
            assert_eq!(b.tokens.len(), 10);
            assert_eq!(b.doc_ids.len(), 10);
            assert_eq!(b.loss_mask.len(), 10);
            assert_eq!(*b.cu_seqlens.last().unwrap(), b.real_tokens);
        }
        assert!(res.stats.utilization_pct >= res.stats.naive_utilization_pct);
        // Lengths 2 and 3 are below min_tokens=4 and are skipped.
        assert_eq!(res.stats.docs_skipped, 2);
        assert_eq!(res.stats.total_tokens, 15);
    }

    #[test]
    fn test_greedy_and_split_and_skip() {
        let seqs = vec![seq(25, 7), seq(3, 8), seq(2, 9), seq(8, 6)];
        let opts = PackOptions {
            seq_len: 10,
            strategy: Strategy::GreedyFit,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.stats.docs_split, 1);
        assert_eq!(res.stats.docs_skipped, 2);
        assert_eq!(res.stats.docs_packed, 2);
    }

    #[test]
    fn test_isolate_boundary_mode() {
        let seqs = vec![seq(4, 1), seq(4, 2)];
        let opts = PackOptions {
            seq_len: 10,
            boundary_mode: true,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.blocks.len(), 2);
        for b in &res.blocks {
            assert_eq!(b.attention_boundaries.len(), 1);
        }
    }

    #[test]
    fn test_loss_mask_first_token_and_attention() {
        let seqs = vec![seq(4, 1), seq(4, 2)];
        let opts = PackOptions {
            seq_len: 8,
            mask_first_token_per_doc: true,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.blocks.len(), 1);
        let b = &res.blocks[0];
        assert_eq!(b.loss_mask, vec![0, 1, 1, 1, 0, 1, 1, 1]);
        assert_eq!(b.doc_ids, vec![0, 0, 0, 0, 1, 1, 1, 1]);
        let m = build_block_diagonal_mask(b);
        assert_eq!(m[4][0], 0);
        assert_eq!(m[5][4], 1);
        assert_eq!(m[3][0], 1);
    }

    #[test]
    fn test_tokenize_deterministic() {
        let a = simple_tokenize("Hello, world!", 50_257, 1);
        let b = simple_tokenize("Hello, world!", 50_257, 1);
        assert_eq!(a, b);
        assert_eq!(a.len(), 5);
        assert_eq!(*a.last().unwrap(), 1);
        assert!(simple_tokenize("   ", 50_257, 1).is_empty());
    }

    #[test]
    fn test_zero_seq_len_errors() {
        let opts = PackOptions {
            seq_len: 0,
            ..Default::default()
        };
        assert!(pack_sequences(&[], &opts).is_err());
    }
}
