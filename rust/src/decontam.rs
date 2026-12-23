// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic n-gram decontamination against evaluation benchmarks.

use crate::dedup::{normalize_text, sha256};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone)]
pub struct DecontamConfig {
    pub ngram_size: usize,
    pub max_overlapping_ngrams: usize,
}

impl Default for DecontamConfig {
    fn default() -> Self {
        Self {
            ngram_size: 13,
            max_overlapping_ngrams: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DecontamReport {
    pub total: usize,
    pub clean: usize,
    pub contaminated: usize,
    pub clean_indices: Vec<usize>,
    pub contaminated_indices: Vec<usize>,
    pub match_counts: BTreeMap<usize, usize>,
}

fn word_ngrams(text: &str, n: usize) -> HashSet<[u8; 16]> {
    let norm = normalize_text(text);
    let words: Vec<&str> = norm.split_whitespace().collect();
    let mut out = HashSet::new();
    if words.len() < n || n == 0 {
        return out;
    }
    for win in words.windows(n) {
        let joined = win.join(" ");
        let digest = sha256(joined.as_bytes());
        let mut key = [0u8; 16];
        key.copy_from_slice(&digest[..16]);
        out.insert(key);
    }
    out
}

#[derive(Debug, Clone)]
pub struct EvalIndex {
    ngram_size: usize,
    ngrams: HashSet<[u8; 16]>,
    pub eval_docs: usize,
}

impl EvalIndex {
    pub fn new(ngram_size: usize) -> Result<Self, String> {
        if ngram_size == 0 {
            return Err("ngram_size must be >= 1".to_string());
        }
        Ok(Self {
            ngram_size,
            ngrams: HashSet::new(),
            eval_docs: 0,
        })
    }

    pub fn add_documents(&mut self, docs: &[String]) -> usize {
        let mut added = 0usize;
        for doc in docs {
            self.eval_docs += 1;
            let before = self.ngrams.len();
            self.ngrams.extend(word_ngrams(doc, self.ngram_size));
            added += self.ngrams.len() - before;
        }
        added
    }

    pub fn overlap_count(&self, text: &str) -> usize {
        if self.ngrams.is_empty() {
            return 0;
        }
        word_ngrams(text, self.ngram_size)
            .iter()
            .filter(|g| self.ngrams.contains(*g))
            .count()
    }

    pub fn len(&self) -> usize {
        self.ngrams.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ngrams.is_empty()
    }
}

pub fn decontaminate_documents(
    documents: &[String],
    eval_documents: &[String],
    cfg: &DecontamConfig,
) -> Result<DecontamReport, String> {
    let mut index = EvalIndex::new(cfg.ngram_size)?;
    index.add_documents(eval_documents);
    let mut report = DecontamReport::default();
    for (idx, doc) in documents.iter().enumerate() {
        report.total += 1;
        let hits = index.overlap_count(doc);
        if hits > cfg.max_overlapping_ngrams {
            report.contaminated += 1;
            report.contaminated_indices.push(idx);
            report.match_counts.insert(idx, hits);
        } else {
            report.clean += 1;
            report.clean_indices.push(idx);
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decontaminate_catches_eval_overlap() {
        let eval_docs = vec![
            "The quick brown fox jumps over the lazy dog near the river bank yesterday".to_string(),
        ];
        let train_docs = vec![
            "Completely unrelated training example about sequence packing and binary shards.".to_string(),
            "Some prefix text: The quick brown fox jumps over the lazy dog near the river bank yesterday and more.".to_string(),
        ];
        let rep = decontaminate_documents(
            &train_docs,
            &eval_docs,
            &DecontamConfig {
                ngram_size: 8,
                max_overlapping_ngrams: 0,
            },
        )
        .unwrap();
        assert_eq!(rep.clean, 1);
        assert_eq!(rep.contaminated, 1);
        assert_eq!(rep.clean_indices, vec![0]);
        assert_eq!(rep.contaminated_indices, vec![1]);
    }
}
