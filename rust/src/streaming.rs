// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Bounded-memory streaming and deterministic multi-core parallel pipeline in Rust.

use crate::curation::{curate_document, CurationConfig};
use crate::dedup::exact_hash;
use crate::packing::{pack_sequences, simple_tokenize, PackOptions, PackedBlock};
use crate::tokenizer::BpeTokenizer;
use std::collections::{HashSet, VecDeque};

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub chunk_size: usize,
    pub workers: usize,
    pub max_dedup_memory_docs: usize,
    pub use_bpe: bool,
    pub curation: CurationConfig,
    pub pack: PackOptions,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            chunk_size: 1024,
            workers: 1,
            max_dedup_memory_docs: 200_000,
            use_bpe: true,
            curation: CurationConfig::default(),
            pack: PackOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StreamingReport {
    pub records_processed: usize,
    pub kept_after_curation: usize,
    pub dropped_by_curation: usize,
    pub exact_duplicates: usize,
    pub unique_docs_packed: usize,
    pub blocks: Vec<PackedBlock>,
}

/// Run a bounded-memory chunked streaming pipeline with deterministic multi-core curation & tokenization.
///
/// Produces identical output blocks regardless of \`cfg.workers\` (1 vs N).
pub fn run_streaming_pipeline<I>(
    documents: I,
    cfg: &StreamingConfig,
    tokenizer: Option<&BpeTokenizer>,
) -> Result<StreamingReport, String>
where
    I: IntoIterator<Item = String>,
{
    let chunk_size = cfg.chunk_size.max(1);
    let workers = cfg.workers.max(1);
    let max_dedup = cfg.max_dedup_memory_docs.max(1);
    let builtin_tok = if cfg.use_bpe && tokenizer.is_none() {
        Some(BpeTokenizer::builtin())
    } else {
        None
    };
    let bpe = tokenizer.or(builtin_tok.as_ref());

    let mut report = StreamingReport::default();
    let mut seen_exact: HashSet<String> = HashSet::new();
    let mut seen_order: VecDeque<String> = VecDeque::new();
    let mut next_block_id = 0usize;

    let mut iter = documents.into_iter().enumerate();
    loop {
        let mut chunk: Vec<(usize, String)> = Vec::with_capacity(chunk_size);
        for _ in 0..chunk_size {
            if let Some(item) = iter.next() {
                chunk.push(item);
            } else {
                break;
            }
        }
        if chunk.is_empty() {
            break;
        }

        // Parallel curation + tokenization across \`workers\` OS threads, reassembled in exact input order
        let mut processed: Vec<(usize, bool, String, Vec<u32>)> = if workers > 1 && chunk.len() > 1 {
            let per_worker = chunk.len().div_ceil(workers);
            let mut out = Vec::with_capacity(chunk.len());
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for slice in chunk.chunks(per_worker) {
                    let cur_cfg = &cfg.curation;
                    handles.push(s.spawn(move || {
                        slice
                            .iter()
                            .map(|(idx, text)| {
                                let rec = curate_document(text, *idx, None, false, cur_cfg);
                                if !rec.kept() {
                                    (*idx, false, String::new(), Vec::new())
                                } else {
                                    let toks = match bpe {
                                        Some(t) => t.encode(&rec.text, true),
                                        None => simple_tokenize(&rec.text, 50_257, 1),
                                    };
                                    (*idx, true, rec.text, toks)
                                }
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                for h in handles {
                    out.extend(h.join().unwrap());
                }
            });
            out.sort_by_key(|r| r.0);
            out
        } else {
            chunk
                .iter()
                .map(|(idx, text)| {
                    let rec = curate_document(text, *idx, None, false, &cfg.curation);
                    if !rec.kept() {
                        (*idx, false, String::new(), Vec::new())
                    } else {
                        let toks = match bpe {
                            Some(t) => t.encode(&rec.text, true),
                            None => simple_tokenize(&rec.text, 50_257, 1),
                        };
                        (*idx, true, rec.text, toks)
                    }
                })
                .collect()
        };

        let mut chunk_seqs: Vec<Vec<u32>> = Vec::new();
        for (_, kept, cleaned, toks) in processed.drain(..) {
            report.records_processed += 1;
            if !kept {
                report.dropped_by_curation += 1;
                continue;
            }
            report.kept_after_curation += 1;
            let h = exact_hash(&cleaned);
            if seen_exact.contains(&h) {
                report.exact_duplicates += 1;
                continue;
            }
            seen_exact.insert(h.clone());
            seen_order.push_back(h);
            if seen_order.len() > max_dedup {
                if let Some(old) = seen_order.pop_front() {
                    seen_exact.remove(&old);
                }
            }
            report.unique_docs_packed += 1;
            chunk_seqs.push(toks);
        }

        if !chunk_seqs.is_empty() {
            let pres = pack_sequences(&chunk_seqs, &cfg.pack)?;
            for mut b in pres.blocks {
                b.block_id = next_block_id;
                next_block_id += 1;
                report.blocks.push(b);
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::Strategy;

    #[test]
    fn test_streaming_deterministic_across_worker_counts() {
        let docs: Vec<String> = (0..60)
            .map(|i| {
                format!(
                    "Document {i} explains deterministic sequence packing and bounded-memory streaming \
                     curation pipelines for independent developers and small research laboratories."
                )
            })
            .collect();

        let cfg1 = StreamingConfig {
            chunk_size: 20,
            workers: 1,
            pack: PackOptions {
                seq_len: 64,
                strategy: Strategy::OptimizedBestFitDecreasing,
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg4 = StreamingConfig {
            workers: 4,
            ..cfg1.clone()
        };

        let r1 = run_streaming_pipeline(docs.clone(), &cfg1, None).unwrap();
        let r4 = run_streaming_pipeline(docs, &cfg4, None).unwrap();
        assert_eq!(r1.records_processed, 60);
        assert_eq!(r1.unique_docs_packed, r4.unique_docs_packed);
        assert_eq!(r1.blocks, r4.blocks);
    }
}
