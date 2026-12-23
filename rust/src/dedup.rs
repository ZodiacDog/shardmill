// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic exact SHA-256 and near-duplicate MinHash + LSH deduplication.
//!
//! Exact 1:1 port of "shardmill/dedup.py". Pure std; MinHash uses wrapping
//! 64-bit arithmetic and "u128" intermediates for the modular products.

use crate::curation::{py_is_space, py_strip};
use std::collections::{BTreeSet, HashMap, HashSet};

const MERSENNE_PRIME: u64 = (1 << 61) - 1;
const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Configuration for exact + MinHash LSH deduplication.
#[derive(Debug, Clone, PartialEq)]
pub struct DedupConfig {
    pub ngram_size: usize,
    pub num_perm: usize,
    pub jaccard_threshold: f64,
    pub bands: Option<usize>,
    pub seed: u64,
    pub verify_exact_jaccard: bool,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            ngram_size: 3,
            num_perm: 64,
            jaccard_threshold: 0.80,
            bands: None,
            seed: 0x5A4D111,
            verify_exact_jaccard: true,
        }
    }
}

/// Accounting report for exact and near-duplicate removal.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DedupReport {
    pub total: usize,
    pub kept: usize,
    pub exact_duplicates: usize,
    pub near_duplicates: usize,
    pub kept_indices: Vec<usize>,
    pub dropped_indices: Vec<usize>,
    pub clusters: HashMap<usize, Vec<usize>>,
}

impl DedupReport {
    pub fn duplicate_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.exact_duplicates + self.near_duplicates) as f64 / self.total as f64
        }
    }
}

/// Canonical lowercase whitespace-collapsed normalization for dedup hashing.
pub fn normalize_text(text: &str) -> String {
    let stripped = py_strip(text);
    let mut out = String::with_capacity(stripped.len());
    let mut in_ws = false;
    for c in stripped.chars() {
        if py_is_space(c) {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.extend(c.to_lowercase());
            in_ws = false;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Compute the SHA-256 digest of "data".
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    #[allow(clippy::chunks_exact_to_as_chunks)]
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hv, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

/// Return hex SHA-256 digest of normalized text.
pub fn exact_hash(text: &str) -> String {
    hex(&sha256(normalize_text(text).as_bytes()))
}

// ---------------------------------------------------------------------------
// MinHash
// ---------------------------------------------------------------------------

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn splitmix64(x: u64) -> u64 {
    let mut x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic permutation coefficients "(a, b)" for "num_perm" hashes.
pub fn permutation_coeffs(num_perm: usize, seed: u64) -> Vec<(u64, u64)> {
    let mut coeffs = Vec::with_capacity(num_perm);
    let mut state = seed;
    for _ in 0..num_perm {
        state = splitmix64(state);
        let a = (state % (MERSENNE_PRIME - 1)) + 1;
        state = splitmix64(state);
        let b = state % MERSENNE_PRIME;
        coeffs.push((a, b));
    }
    coeffs
}

/// Hash word n-grams (or character n-grams if too few words) to 64-bit FNV-1a ints.
pub fn word_shingles(text: &str, ngram_size: usize) -> HashSet<u64> {
    let norm = normalize_text(text);
    let mut out = HashSet::new();
    if norm.is_empty() {
        return out;
    }
    let tokens: Vec<&str> = norm.split(' ').collect();
    if tokens.len() >= ngram_size && ngram_size > 0 {
        for i in 0..=(tokens.len() - ngram_size) {
            out.insert(fnv1a_64(tokens[i..i + ngram_size].join(" ").as_bytes()));
        }
        return out;
    }
    let chars: Vec<char> = norm.chars().collect();
    let k = 3.max(ngram_size).min(chars.len());
    if k == 0 {
        return out;
    }
    for i in 0..=(chars.len() - k) {
        let s: String = chars[i..i + k].iter().collect();
        out.insert(fnv1a_64(s.as_bytes()));
    }
    out
}

/// Compute deterministic MinHash signature over 64-bit shingle hashes.
pub fn minhash_signature(shingles: &HashSet<u64>, coeffs: &[(u64, u64)]) -> Vec<u64> {
    if shingles.is_empty() {
        return vec![MERSENNE_PRIME; coeffs.len()];
    }
    let mut sig = vec![MERSENNE_PRIME; coeffs.len()];
    for &sh in shingles {
        let x = sh % MERSENNE_PRIME;
        for (i, &(a, b)) in coeffs.iter().enumerate() {
            let v = ((a as u128 * x as u128 + b as u128) % MERSENNE_PRIME as u128) as u64;
            if v < sig[i] {
                sig[i] = v;
            }
        }
    }
    sig
}

/// Estimated Jaccard similarity between two MinHash signatures.
pub fn signature_jaccard(sig_a: &[u64], sig_b: &[u64]) -> f64 {
    if sig_a.is_empty() || sig_a.len() != sig_b.len() {
        return 0.0;
    }
    let matches = sig_a.iter().zip(sig_b).filter(|(a, b)| a == b).count();
    matches as f64 / sig_a.len() as f64
}

/// Exact Jaccard similarity between two shingle sets.
pub fn exact_jaccard(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let union = a.union(b).count();
    if union == 0 {
        0.0
    } else {
        a.intersection(b).count() as f64 / union as f64
    }
}

/// Pick "(bands, rows_per_band)" maximizing LSH sensitivity around threshold.
#[allow(clippy::manual_is_multiple_of)]
pub fn choose_bands(num_perm: usize, threshold: f64) -> (usize, usize) {
    let mut best_b = 1;
    let mut best_r = num_perm;
    let mut best_err = f64::INFINITY;
    for b in 1..=num_perm {
        if num_perm % b != 0 {
            continue;
        }
        let r = num_perm / b;
        let approx_t = (1.0 / b as f64).powf(1.0 / r as f64);
        let err = (approx_t - threshold).abs();
        if err < best_err {
            best_err = err;
            best_b = b;
            best_r = r;
        }
    }
    (best_b, best_r)
}

/// Run exact SHA-256 + deterministic MinHash LSH deduplication.
///
/// Keeps the first representative of each exact or near-duplicate cluster.
#[allow(clippy::manual_is_multiple_of)]
pub fn deduplicate_documents(documents: &[String], cfg: &DedupConfig) -> Result<DedupReport, String> {
    let (bands, rows) = match cfg.bands {
        Some(b) => {
            if b == 0 || cfg.num_perm % b != 0 {
                return Err("num_perm must be divisible by bands".to_string());
            }
            (b, cfg.num_perm / b)
        }
        None => choose_bands(cfg.num_perm, cfg.jaccard_threshold),
    };

    let coeffs = permutation_coeffs(cfg.num_perm, cfg.seed);
    let mut seen_exact: HashMap<String, usize> = HashMap::new();
    let mut buckets: Vec<HashMap<Vec<u64>, Vec<usize>>> = vec![HashMap::new(); bands];
    let mut kept_sigs: HashMap<usize, Vec<u64>> = HashMap::new();
    let mut kept_shingles: HashMap<usize, HashSet<u64>> = HashMap::new();
    let mut report = DedupReport::default();

    for (idx, text) in documents.iter().enumerate() {
        report.total += 1;
        let digest = exact_hash(text);
        if let Some(&rep) = seen_exact.get(&digest) {
            report.exact_duplicates += 1;
            report.dropped_indices.push(idx);
            report.clusters.entry(rep).or_insert_with(|| vec![rep]).push(idx);
            continue;
        }

        let shingles = word_shingles(text, cfg.ngram_size);
        let sig = minhash_signature(&shingles, &coeffs);

        let mut candidates: BTreeSet<usize> = BTreeSet::new();
        let mut band_keys: Vec<Vec<u64>> = Vec::with_capacity(bands);
        for (b, bucket) in buckets.iter().enumerate() {
            let key = sig[b * rows..(b + 1) * rows].to_vec();
            if let Some(hits) = bucket.get(&key) {
                candidates.extend(hits.iter().copied());
            }
            band_keys.push(key);
        }

        let mut matched_rep: Option<usize> = None;
        for &cand in &candidates {
            let sim = if cfg.verify_exact_jaccard {
                exact_jaccard(&shingles, &kept_shingles[&cand])
            } else {
                signature_jaccard(&sig, &kept_sigs[&cand])
            };
            if sim >= cfg.jaccard_threshold {
                matched_rep = Some(cand);
                break;
            }
        }

        if let Some(rep) = matched_rep {
            report.near_duplicates += 1;
            report.dropped_indices.push(idx);
            report.clusters.entry(rep).or_insert_with(|| vec![rep]).push(idx);
            continue;
        }

        seen_exact.insert(digest, idx);
        kept_sigs.insert(idx, sig);
        if cfg.verify_exact_jaccard {
            kept_shingles.insert(idx, shingles);
        }
        for (b, key) in band_keys.into_iter().enumerate() {
            buckets[b].entry(key).or_default().push(idx);
        }
        report.kept += 1;
        report.kept_indices.push(idx);
        report.clusters.insert(idx, vec![idx]);
    }
    Ok(report)
}


#[derive(Debug, Clone)]
pub struct ParagraphDedupConfig {
    pub min_paragraph_chars: usize,
    pub max_occurrences: usize,
    pub drop_empty_documents: bool,
}

impl Default for ParagraphDedupConfig {
    fn default() -> Self {
        Self {
            min_paragraph_chars: 32,
            max_occurrences: 1,
            drop_empty_documents: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ParagraphDedupReport {
    pub total_documents: usize,
    pub kept_documents: usize,
    pub total_paragraphs: usize,
    pub removed_paragraphs: usize,
    pub documents: Vec<String>,
    pub kept_indices: Vec<usize>,
}

/// Remove duplicate paragraphs across a corpus while preserving unique paragraphs.
pub fn deduplicate_paragraphs(
    documents: &[String],
    cfg: &ParagraphDedupConfig,
) -> ParagraphDedupReport {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut report = ParagraphDedupReport::default();

    for (idx, doc) in documents.iter().enumerate() {
        report.total_documents += 1;
        let mut raw_paras = Vec::new();
        let mut buf: Vec<&str> = Vec::new();
        for line in doc.trim().lines() {
            if line.trim().is_empty() {
                if !buf.is_empty() {
                    raw_paras.push(buf.join("\n"));
                    buf.clear();
                }
            } else {
                buf.push(line);
            }
        }
        if !buf.is_empty() {
            raw_paras.push(buf.join("\n"));
        }

        let mut kept_paras = Vec::new();
        for para in raw_paras {
            let p = para.trim();
            if p.is_empty() {
                continue;
            }
            report.total_paragraphs += 1;
            if p.chars().count() < cfg.min_paragraph_chars {
                kept_paras.push(p.to_string());
                continue;
            }
            let h = exact_hash(p);
            let cnt = seen.get(&h).copied().unwrap_or(0);
            if cnt >= cfg.max_occurrences {
                report.removed_paragraphs += 1;
                continue;
            }
            seen.insert(h, cnt + 1);
            kept_paras.push(p.to_string());
        }

        if !kept_paras.is_empty() || !cfg.drop_empty_documents {
            report.kept_documents += 1;
            report.kept_indices.push(idx);
            report.documents.push(kept_paras.join("\n\n"));
        }
    }
    report
}

#[derive(Debug, Clone)]
pub struct SemanticDedupConfig {
    pub cosine_threshold: f64,
    pub embedding_dim: usize,
    pub char_ngram: usize,
}

impl Default for SemanticDedupConfig {
    fn default() -> Self {
        Self {
            cosine_threshold: 0.88,
            embedding_dim: 128,
            char_ngram: 4,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SemanticDedupReport {
    pub total: usize,
    pub kept: usize,
    pub semantic_duplicates: usize,
    pub kept_indices: Vec<usize>,
    pub dropped_indices: Vec<usize>,
}

/// Deterministic zero-dependency L2-normalized signed projection embedding matching Python.
pub fn hash_projection_embed(text: &str, dim: usize, char_ngram: usize) -> Vec<f64> {
    let mut vec = vec![0.0f64; dim];
    if dim == 0 {
        return vec;
    }
    let norm = normalize_text(text);
    if norm.is_empty() {
        return vec;
    }
    let words: Vec<&str> = norm.split_whitespace().collect();
    let mut features = Vec::new();
    for w in &words {
        features.push(format!("w:{w}"));
    }
    for win in words.windows(2) {
        features.push(format!("b:{}_{}", win[0], win[1]));
    }
    let chars: Vec<char> = norm.chars().collect();
    if chars.len() >= char_ngram && char_ngram > 0 {
        let step = (chars.len() / 512).max(1);
        let mut i = 0;
        while i + char_ngram <= chars.len() {
            let sub: String = chars[i..i + char_ngram].iter().collect();
            features.push(format!("c:{sub}"));
            i += step;
        }
    }
    for feat in features {
        let digest = sha256(feat.as_bytes());
        let val = u64::from_le_bytes(digest[..8].try_into().unwrap());
        let bucket = (val as usize) % dim;
        let sign = if (val >> 63) == 0 { 1.0 } else { -1.0 };
        vec[bucket] += sign;
    }
    let mag: f64 = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if mag > 0.0 {
        let inv = 1.0 / mag;
        for x in &mut vec {
            *x *= inv;
        }
    }
    vec
}

pub fn semantic_deduplicate(documents: &[String], cfg: &SemanticDedupConfig) -> SemanticDedupReport {
    let mut report = SemanticDedupReport {
        total: documents.len(),
        ..Default::default()
    };
    let mut kept_vecs: Vec<(usize, Vec<f64>)> = Vec::new();
    for (idx, doc) in documents.iter().enumerate() {
        let vec = hash_projection_embed(doc, cfg.embedding_dim, cfg.char_ngram);
        let is_dup = kept_vecs.iter().any(|(_, rep)| {
            let dot: f64 = vec.iter().zip(rep.iter()).map(|(a, b)| a * b).sum();
            dot >= cfg.cosine_threshold
        });
        if is_dup {
            report.semantic_duplicates += 1;
            report.dropped_indices.push(idx);
        } else {
            kept_vecs.push((idx, vec));
            report.kept += 1;
            report.kept_indices.push(idx);
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = "a".repeat(1000);
        assert_eq!(sha256(long.as_bytes()).len(), 32);
    }

    #[test]
    fn test_normalize_and_exact_hash() {
        assert_eq!(normalize_text("  Hello\t\n WORLD  "), "hello world");
        assert_eq!(exact_hash("Hello World"), exact_hash("  hello   world "));
    }

    #[test]
    fn test_shingles_and_signature() {
        let s = word_shingles("one two three four", 3);
        assert_eq!(s.len(), 2);
        let short = word_shingles("ab cd", 3);
        assert!(!short.is_empty());
        let coeffs = permutation_coeffs(64, 0x5A4D111);
        let sig = minhash_signature(&s, &coeffs);
        assert_eq!(sig.len(), 64);
        assert_eq!(signature_jaccard(&sig, &sig), 1.0);
        let empty = minhash_signature(&HashSet::new(), &coeffs);
        assert!(empty.iter().all(|&v| v == MERSENNE_PRIME));
    }

    #[test]
    fn test_choose_bands() {
        let (b, r) = choose_bands(64, 0.8);
        assert_eq!(b * r, 64);
    }

    #[test]
    fn test_dedup_exact_and_near() {
        let base = "The quick brown fox jumps over the lazy dog while the sun sets behind the hills";
        let near = "The quick brown fox jumps over the lazy dog while the sun sets behind the hill";
        let docs: Vec<String> = vec![
            base.to_string(),
            "  the QUICK brown fox jumps over the lazy dog while the sun sets behind the hills ".to_string(),
            near.to_string(),
            "Completely different text about marine biology and coral reef ecosystems in the pacific".to_string(),
        ];
        let rep = deduplicate_documents(&docs, &DedupConfig::default()).unwrap();
        assert_eq!(rep.total, 4);
        assert_eq!(rep.exact_duplicates, 1);
        assert_eq!(rep.near_duplicates, 1);
        assert_eq!(rep.kept_indices, vec![0, 3]);
        assert_eq!(rep.clusters[&0], vec![0, 1, 2]);
    }

    #[test]
    fn test_invalid_bands() {
        let cfg = DedupConfig {
            bands: Some(5),
            ..Default::default()
        };
        assert!(deduplicate_documents(&[], &cfg).is_err());
    }
}
