// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Zero-waste sequence packing with 7 strategies, multithreaded packing, and strict boundary isolation.
//!
//! Exact 1:1 parity with "shardmill/packing.py".

use crate::policy::{self, PACK_BFD, PACK_ISOLATE_BLOCK, PACK_SKIP, PACK_SPLIT_AND_PACK};
use std::collections::VecDeque;

/// Deterministic hash tokenizer for offline packing and benchmarks.
///
/// For cross-language identical token IDs, use \`crate::tokenizer::BpeTokenizer\`.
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

/// Packing strategy (7 strategies matching Python).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    BestFitDecreasing,
    OptimizedBestFitDecreasing,
    FirstFitDecreasing,
    GreedyFit,
    BestFitOnline,
    WorstFit,
    Spfhp,
}

impl Strategy {
    pub fn parse(s: &str) -> Option<Strategy> {
        match s {
            "best_fit_decreasing" | "bfd" => Some(Strategy::BestFitDecreasing),
            "optimized_best_fit_decreasing" | "obfd" => Some(Strategy::OptimizedBestFitDecreasing),
            "first_fit_decreasing" | "ffd" => Some(Strategy::FirstFitDecreasing),
            "greedy_fit" | "greedy" => Some(Strategy::GreedyFit),
            "best_fit_online" | "bf" => Some(Strategy::BestFitOnline),
            "worst_fit" | "wf" => Some(Strategy::WorstFit),
            "spfhp" => Some(Strategy::Spfhp),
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
    pub workers: usize,
    pub chunk_size: usize,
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
            workers: 1,
            chunk_size: 4096,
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

/// Index of remaining bin capacities for O(1)-amortized Best-Fit lookup.
///
/// One bit per capacity records whether any open bin has that remaining
/// capacity, so the tightest fit >= need is found by scanning 64-bit words
/// from `need` upward. Each capacity keeps its open bins in FIFO order, so
/// ties go to the earliest bin and results are deterministic.
struct RemainingCapacityIndex {
    seq_len: usize,
    bits: Vec<u64>,
    buckets: Vec<VecDeque<usize>>,
}

impl RemainingCapacityIndex {
    fn new(seq_len: usize) -> Self {
        Self {
            seq_len,
            bits: vec![0u64; seq_len / 64 + 1],
            buckets: vec![VecDeque::new(); seq_len + 1],
        }
    }

    fn push(&mut self, cap: usize, bin_idx: usize) {
        if cap == 0 || cap > self.seq_len {
            return;
        }
        let q = &mut self.buckets[cap];
        q.push_back(bin_idx);
        if q.len() == 1 {
            self.bits[cap / 64] |= 1u64 << (cap % 64);
        }
    }

    fn pop_min_ge(&mut self, need: usize) -> Option<(usize, usize)> {
        if need > self.seq_len {
            return None;
        }
        let need = need.max(1);
        let mut w = need / 64;
        let mut word = self.bits[w] & (!0u64 << (need % 64));
        let cap = loop {
            if word != 0 {
                break w * 64 + word.trailing_zeros() as usize;
            }
            w += 1;
            if w >= self.bits.len() {
                return None;
            }
            word = self.bits[w];
        };
        if cap > self.seq_len {
            return None;
        }
        let q = &mut self.buckets[cap];
        let bin_idx = q.pop_front()?;
        if q.is_empty() {
            self.bits[cap / 64] &= !(1u64 << (cap % 64));
        }
        Some((cap, bin_idx))
    }
}

fn pack_prepared_obfd(
    prepared: &[(usize, Vec<u32>, i32)],
    seq_len: usize,
    sort_decreasing: bool,
) -> Vec<Bin> {
    let mut order: Vec<usize> = (0..prepared.len()).collect();
    if sort_decreasing {
        order.sort_by(|&a, &b| {
            prepared[b]
                .1
                .len()
                .cmp(&prepared[a].1.len())
                .then_with(|| prepared[a].0.cmp(&prepared[b].0))
        });
    }
    let mut bins: Vec<Bin> = Vec::new();
    let mut index = RemainingCapacityIndex::new(seq_len);
    for idx in order {
        let (doc_idx, ref seg, action) = prepared[idx];
        let seg_len = seg.len();
        if action == PACK_ISOLATE_BLOCK {
            bins.push(Bin {
                segments: vec![(doc_idx, seg.clone())],
                used: seg_len,
                isolated: true,
            });
            continue;
        }
        if let Some((old_rem, bin_idx)) = index.pop_min_ge(seg_len) {
            bins[bin_idx].segments.push((doc_idx, seg.clone()));
            bins[bin_idx].used += seg_len;
            let new_rem = old_rem - seg_len;
            if new_rem > 0 {
                index.push(new_rem, bin_idx);
            }
        } else {
            let bin_idx = bins.len();
            bins.push(Bin {
                segments: vec![(doc_idx, seg.clone())],
                used: seg_len,
                isolated: false,
            });
            let rem = seq_len - seg_len;
            if rem > 0 {
                index.push(rem, bin_idx);
            }
        }
    }
    bins
}

fn pack_prepared_spfhp(prepared: &[(usize, Vec<u32>, i32)], seq_len: usize) -> Vec<Bin> {
    let mut bins: Vec<Bin> = Vec::new();
    let mut by_len: Vec<Vec<(usize, Vec<u32>)>> = vec![Vec::new(); seq_len + 1];
    for (doc_idx, seg, action) in prepared {
        if *action == PACK_ISOLATE_BLOCK {
            bins.push(Bin {
                segments: vec![(*doc_idx, seg.clone())],
                used: seg.len(),
                isolated: true,
            });
        } else {
            by_len[seg.len()].push((*doc_idx, seg.clone()));
        }
    }
    let mut open_by_rem: Vec<VecDeque<usize>> = vec![VecDeque::new(); seq_len + 1];
    for length in (1..=seq_len).rev() {
        let bucket = std::mem::take(&mut by_len[length]);
        for (doc_idx, seg) in bucket {
            let mut placed = false;
            for rem in length..=seq_len {
                if let Some(bidx) = open_by_rem[rem].pop_front() {
                    bins[bidx].segments.push((doc_idx, seg.clone()));
                    bins[bidx].used += length;
                    let new_rem = rem - length;
                    if new_rem > 0 {
                        open_by_rem[new_rem].push_back(bidx);
                    }
                    placed = true;
                    break;
                }
            }
            if !placed {
                let bidx = bins.len();
                bins.push(Bin {
                    segments: vec![(doc_idx, seg)],
                    used: length,
                    isolated: false,
                });
                let new_rem = seq_len - length;
                if new_rem > 0 {
                    open_by_rem[new_rem].push_back(bidx);
                }
            }
        }
    }
    bins
}

fn pack_prepared_linear(
    prepared: &[(usize, Vec<u32>, i32)],
    seq_len: usize,
    strategy: Strategy,
) -> Vec<Bin> {
    let mut order: Vec<usize> = (0..prepared.len()).collect();
    if matches!(
        strategy,
        Strategy::BestFitDecreasing | Strategy::FirstFitDecreasing
    ) {
        order.sort_by(|&a, &b| {
            prepared[b]
                .1
                .len()
                .cmp(&prepared[a].1.len())
                .then_with(|| prepared[a].0.cmp(&prepared[b].0))
        });
    }

    let mut bins: Vec<Bin> = Vec::new();
    for idx in order {
        let (doc_idx, ref seg, action) = prepared[idx];
        let seg_len = seg.len();
        if action == PACK_ISOLATE_BLOCK {
            bins.push(Bin {
                segments: vec![(doc_idx, seg.clone())],
                used: seg_len,
                isolated: true,
            });
            continue;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_rem: usize = if strategy == Strategy::WorstFit {
            0
        } else {
            seq_len + 1
        };
        for (i, b) in bins.iter().enumerate() {
            if b.isolated {
                continue;
            }
            let rem = seq_len - b.used;
            if rem >= seg_len {
                if matches!(strategy, Strategy::GreedyFit | Strategy::FirstFitDecreasing) {
                    best_idx = Some(i);
                    break;
                }
                let after = rem - seg_len;
                if strategy == Strategy::WorstFit {
                    if best_idx.is_none() || after > best_rem {
                        best_rem = after;
                        best_idx = Some(i);
                    }
                } else if after < best_rem {
                    best_rem = after;
                    best_idx = Some(i);
                    if after == 0 {
                        break;
                    }
                }
            }
        }
        if let Some(bi) = best_idx {
            bins[bi].segments.push((doc_idx, seg.clone()));
            bins[bi].used += seg_len;
        } else {
            bins.push(Bin {
                segments: vec![(doc_idx, seg.clone())],
                used: seg_len,
                isolated: false,
            });
        }
    }
    bins
}

fn pack_prepared_chunk(
    prepared: &[(usize, Vec<u32>, i32)],
    seq_len: usize,
    strategy: Strategy,
) -> Vec<Bin> {
    match strategy {
        Strategy::OptimizedBestFitDecreasing => pack_prepared_obfd(prepared, seq_len, true),
        Strategy::BestFitOnline => pack_prepared_obfd(prepared, seq_len, false),
        Strategy::Spfhp => pack_prepared_spfhp(prepared, seq_len),
        _ => pack_prepared_linear(prepared, seq_len, strategy),
    }
}

fn finalize_bins(
    bins: &[Bin],
    seq_len: usize,
    pad_token_id: u32,
    mask_first: bool,
) -> Vec<PackedBlock> {
    let mut blocks = Vec::with_capacity(bins.len());
    for (block_id, b) in bins.iter().enumerate() {
        let mut tokens = Vec::with_capacity(seq_len);
        let mut doc_ids = Vec::with_capacity(seq_len);
        let mut loss_mask = Vec::with_capacity(seq_len);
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
pub fn pack_sequences(
    sequences: &[Vec<u32>],
    opts: &PackOptions,
) -> Result<PackingResult, String> {
    if opts.seq_len == 0 {
        return Err("seq_len must be > 0".to_string());
    }
    let workers = opts.workers.max(1);
    let chunk_size = opts.chunk_size.max(1);

    let mut docs_skipped = 0usize;
    let mut docs_split = 0usize;
    let mut docs_packed = 0usize;
    let mut prepared: Vec<(usize, Vec<u32>, i32)> = Vec::new();

    for (doc_idx, seq) in sequences.iter().enumerate() {
        let len_cls = policy::seq_len_class(seq.len(), opts.seq_len, opts.min_tokens);
        let (action, _) = policy::pack_policy(
            len_cls,
            0,
            if opts.boundary_mode { 1 } else { 0 },
            0,
        );
        if action == PACK_SKIP {
            docs_skipped += 1;
            continue;
        }
        docs_packed += 1;
        if action == PACK_SPLIT_AND_PACK {
            docs_split += 1;
            let mut start = 0usize;
            while start < seq.len() {
                let end = (start + opts.seq_len).min(seq.len());
                let chunk = seq[start..end].to_vec();
                if chunk.len() >= opts.min_tokens || start == 0 {
                    let sub_action = if opts.boundary_mode {
                        PACK_ISOLATE_BLOCK
                    } else {
                        PACK_BFD
                    };
                    prepared.push((doc_idx, chunk, sub_action));
                }
                start += opts.seq_len;
            }
        } else {
            prepared.push((doc_idx, seq.clone(), action));
        }
    }

    let bins = if workers > 1 && prepared.len() > chunk_size {
        let chunks: Vec<&[(usize, Vec<u32>, i32)]> = prepared.chunks(chunk_size).collect();
        let mut results: Vec<Vec<Bin>> = vec![Vec::new(); chunks.len()];
        let seq_len = opts.seq_len;
        let strategy = opts.strategy;
        std::thread::scope(|s| {
            let chunk_per_worker = chunks.len().div_ceil(workers);
            let mut handles = Vec::new();
            for (wi, slice) in chunks.chunks(chunk_per_worker).enumerate() {
                let start_idx = wi * chunk_per_worker;
                handles.push(s.spawn(move || {
                    slice
                        .iter()
                        .enumerate()
                        .map(|(j, c)| (start_idx + j, pack_prepared_chunk(c, seq_len, strategy)))
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                for (ci, b) in h.join().unwrap() {
                    results[ci] = b;
                }
            }
        });
        results.into_iter().flatten().collect()
    } else {
        pack_prepared_chunk(&prepared, opts.seq_len, opts.strategy)
    };

    let blocks = finalize_bins(
        &bins,
        opts.seq_len,
        opts.pad_token_id,
        opts.mask_first_token_per_doc,
    );
    let total_tokens: usize = blocks.iter().map(|b| b.real_tokens).sum();
    let total_capacity = blocks.len() * opts.seq_len;
    let padding_tokens = total_capacity - total_tokens;
    let util_pct = if total_capacity > 0 {
        100.0 * total_tokens as f64 / total_capacity as f64
    } else {
        0.0
    };
    let naive_blocks = prepared.len();
    let naive_capacity = naive_blocks * opts.seq_len;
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
        seq_len: opts.seq_len,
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

/// Build explicit causal block-diagonal attention mask (1=attend, 0=masked).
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



// ---------------------------------------------------------------------------
// Length-only bin assignment (same work as dedicated length packers)
// ---------------------------------------------------------------------------

/// Segment tree over bins in creation order storing the maximum remaining
/// capacity in each range, so the earliest bin that fits is found in O(log N).
struct FirstFitIndex {
    size: usize,
    tree: Vec<usize>,
}

impl FirstFitIndex {
    fn new() -> Self {
        Self { size: 1, tree: vec![0; 2] }
    }

    fn grow(&mut self) {
        // Double the tree when the number of bins exceeds the leaf count.
        let bins = self.size;
        let mut leaves: Vec<usize> = (0..bins).map(|i| self.tree[bins + i]).collect();
        self.size *= 2;
        leaves.resize(self.size, 0);
        self.tree = vec![0; 2 * self.size];
        for (i, v) in leaves.into_iter().enumerate() {
            self.tree[self.size + i] = v;
        }
        for i in (1..self.size).rev() {
            self.tree[i] = self.tree[2 * i].max(self.tree[2 * i + 1]);
        }
    }

    fn set(&mut self, bin_idx: usize, rem: usize) {
        while bin_idx >= self.size {
            self.grow();
        }
        let mut idx = self.size + bin_idx;
        self.tree[idx] = rem;
        idx >>= 1;
        while idx > 0 {
            self.tree[idx] = self.tree[2 * idx].max(self.tree[2 * idx + 1]);
            idx >>= 1;
        }
    }

    fn first_ge(&self, need: usize) -> Option<usize> {
        if self.tree[1] < need {
            return None;
        }
        let mut node = 1;
        while node < self.size {
            node = if self.tree[2 * node] >= need { 2 * node } else { 2 * node + 1 };
        }
        Some(node - self.size)
    }
}

/// Assign sequences to fixed-capacity bins using only their lengths.
///
/// Returns one bin (a list of input indices) per packed block. Supported
/// strategies: `obfd` (optimized best-fit decreasing), `bfd` (best-fit
/// decreasing) and `ffd` (first-fit decreasing). Lengths above `seq_len`
/// are rejected; zero-length items are skipped.
/// `obfd` and `bfd` both use the same best-fit rule (tightest remaining
/// capacity, earliest bin on ties), matching `pack_sequences`.
pub fn pack_lengths(
    lengths: &[usize],
    seq_len: usize,
    strategy: Strategy,
) -> Result<Vec<Vec<usize>>, String> {
    if seq_len == 0 {
        return Err("seq_len must be > 0".to_string());
    }
    if let Some((i, n)) = lengths.iter().enumerate().find(|(_, n)| **n > seq_len) {
        return Err(format!("length {} at index {} exceeds seq_len {}", n, i, seq_len));
    }
    let mut order: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] > 0).collect();
    let decreasing = !matches!(strategy, Strategy::GreedyFit | Strategy::BestFitOnline);
    if decreasing {
        order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]).then_with(|| a.cmp(&b)));
    }
    let mut bins: Vec<Vec<usize>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();
    match strategy {
        Strategy::OptimizedBestFitDecreasing
        | Strategy::BestFitDecreasing
        | Strategy::BestFitOnline => {
            let mut index = RemainingCapacityIndex::new(seq_len);
            for i in order {
                let n = lengths[i];
                if let Some((old_rem, b)) = index.pop_min_ge(n) {
                    bins[b].push(i);
                    let new_rem = old_rem - n;
                    if new_rem > 0 {
                        index.push(new_rem, b);
                    }
                } else {
                    let b = bins.len();
                    bins.push(vec![i]);
                    let rem = seq_len - n;
                    if rem > 0 {
                        index.push(rem, b);
                    }
                }
            }
        }
        Strategy::FirstFitDecreasing | Strategy::GreedyFit => {
            let mut index = FirstFitIndex::new();
            for i in order {
                let n = lengths[i];
                match index.first_ge(n) {
                    Some(b) => {
                        bins[b].push(i);
                        remaining[b] -= n;
                        index.set(b, remaining[b]);
                    }
                    None => {
                        let b = bins.len();
                        bins.push(vec![i]);
                        remaining.push(seq_len - n);
                        index.set(b, seq_len - n);
                    }
                }
            }
        }
        Strategy::WorstFit | Strategy::Spfhp => {
            return Err("pack_lengths supports obfd, bfd, bf, ffd, and greedy".to_string());
        }
    }
    Ok(bins)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_deterministic() {
        let a = simple_tokenize("Hello, world! 123", 50_257, 1);
        let b = simple_tokenize("Hello, world! 123", 50_257, 1);
        assert_eq!(a, b);
        assert_eq!(*a.last().unwrap(), 1);
    }

    #[test]
    fn test_zero_seq_len_errors() {
        let opts = PackOptions {
            seq_len: 0,
            ..Default::default()
        };
        assert!(pack_sequences(&[vec![1, 2, 3, 4]], &opts).is_err());
    }

    #[test]
    fn test_bfd_packs_and_metadata() {
        let seqs = vec![vec![10; 10], vec![20; 6], vec![30; 6], vec![40; 10]];
        let opts = PackOptions {
            seq_len: 16,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.blocks.len(), 2);
        assert_eq!(res.stats.utilization_pct, 100.0);
        for b in &res.blocks {
            assert_eq!(b.tokens.len(), 16);
            assert_eq!(b.cu_seqlens.first(), Some(&0));
            assert_eq!(b.cu_seqlens.last(), Some(&16));
        }
    }

    #[test]
    fn test_greedy_and_split_and_skip() {
        let seqs = vec![vec![1, 2], vec![3; 20], vec![4; 6]];
        let opts = PackOptions {
            seq_len: 8,
            strategy: Strategy::GreedyFit,
            min_tokens: 4,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.stats.docs_skipped, 1);
        assert_eq!(res.stats.docs_split, 1);
        assert_eq!(res.stats.docs_packed, 2);
    }

    #[test]
    fn test_isolate_boundary_mode() {
        let seqs = vec![vec![1; 6], vec![2; 6]];
        let opts = PackOptions {
            seq_len: 16,
            boundary_mode: true,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.blocks.len(), 2);
        assert_eq!(res.blocks[0].attention_boundaries.len(), 1);
    }

    #[test]
    fn test_loss_mask_first_token_and_attention() {
        let seqs = vec![vec![1; 4], vec![2; 4]];
        let opts = PackOptions {
            seq_len: 10,
            mask_first_token_per_doc: true,
            ..Default::default()
        };
        let res = pack_sequences(&seqs, &opts).unwrap();
        assert_eq!(res.blocks.len(), 1);
        let b = &res.blocks[0];
        assert_eq!(b.loss_mask, vec![0, 1, 1, 1, 0, 1, 1, 1, 0, 0]);
        let mask = build_block_diagonal_mask(b);
        assert_eq!(mask[4][3], 0);
        assert_eq!(mask[4][4], 1);
    }

    #[test]
    fn test_all_seven_strategies_and_multithreaded() {
        let seqs: Vec<Vec<u32>> = (0..120).map(|i| vec![(i % 97) as u32 + 4; 8 + (i % 40)]).collect();
        for strat in [
            Strategy::BestFitDecreasing,
            Strategy::OptimizedBestFitDecreasing,
            Strategy::FirstFitDecreasing,
            Strategy::GreedyFit,
            Strategy::BestFitOnline,
            Strategy::WorstFit,
            Strategy::Spfhp,
        ] {
            let opts = PackOptions {
                seq_len: 64,
                strategy: strat,
                workers: 1,
                ..Default::default()
            };
            let res = pack_sequences(&seqs, &opts).unwrap();
            assert!(!res.blocks.is_empty());
            assert!(res.stats.utilization_pct > 75.0);
        }
        // Multithreaded determinism
        let mt1 = pack_sequences(
            &seqs,
            &PackOptions {
                seq_len: 64,
                strategy: Strategy::OptimizedBestFitDecreasing,
                workers: 4,
                chunk_size: 30,
                ..Default::default()
            },
        )
        .unwrap();
        let mt2 = pack_sequences(
            &seqs,
            &PackOptions {
                seq_len: 64,
                strategy: Strategy::OptimizedBestFitDecreasing,
                workers: 4,
                chunk_size: 30,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(mt1, mt2);
    }
}
