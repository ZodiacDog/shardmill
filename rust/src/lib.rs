// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! shardmill: deterministic AI data curation, exact + near deduplication,
//! zero-waste sequence packing, and SCRAWL-parity policy gates (pure std).

pub mod curation;
pub mod decontam;
pub mod dedup;
pub mod mixing;
pub mod ffi;
pub mod flux_shards;
pub mod json;
pub mod packing;
pub mod parquet;
pub mod policy;
pub mod readers;
pub mod streaming;
pub mod tokenizer;
pub mod training;
pub mod unicode_tables;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_end_to_end_pipeline() {
        let good = "Deterministic curation scores each document by alphabetic density, vocabulary \
            richness, repetition, and character entropy before the policy gate decides whether it \
            belongs in the training corpus. Careful filtering improves downstream model quality.";
        let docs: Vec<String> = vec![
            good.to_string(),
            format!("{} ", good),
            "short".to_string(),
            "Sequence packing places several documents into one fixed length block while keeping \
             attention strictly inside each document so nothing leaks across boundaries at all."
                .to_string(),
        ];
        let crep = curation::curate_corpus(&docs, None, &curation::CurationConfig::default());
        assert_eq!(crep.total, 4);
        let kept = crep.kept_texts();
        assert!(kept.len() >= 2);
        let drep = dedup::deduplicate_documents(&kept, &dedup::DedupConfig::default()).unwrap();
        assert!(drep.exact_duplicates >= 1);
        let uniq: Vec<String> = drep.kept_indices.iter().map(|&i| kept[i].clone()).collect();
        let seqs: Vec<Vec<u32>> = uniq
            .iter()
            .map(|t| packing::simple_tokenize(t, 50_257, 1))
            .collect();
        let opts = packing::PackOptions {
            seq_len: 64,
            ..Default::default()
        };
        let pres = packing::pack_sequences(&seqs, &opts).unwrap();
        assert!(!pres.blocks.is_empty());
        for b in &pres.blocks {
            assert_eq!(b.tokens.len(), 64);
        }
    }

    #[test]
    fn test_version() {
        assert_eq!(VERSION, "0.2.0");
    }
}
