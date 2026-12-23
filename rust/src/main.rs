// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! "shardmill-rs" command-line interface.

use shardmill::curation::{curate_corpus, CurationConfig};
use shardmill::dedup::{deduplicate_documents, DedupConfig};
use shardmill::flux_shards::{write_flux_shards, ShardReader};
use shardmill::json::escape_json_str;
use shardmill::packing::{pack_sequences, simple_tokenize, PackOptions, Strategy};
use shardmill::policy;
use shardmill::readers::read_documents;
use shardmill::tokenizer::BpeTokenizer;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "shardmill-rs <command> [options]

Commands:
  policy-check [--gate curation|pack|curriculum|admission_v2] [a b c d]
        Evaluate a policy gate (four integer inputs), or exhaustively compare all
        inputs against the reference tables when no inputs are given.
  tokenize <text> [--tokenizer builtin-bpe|<path>] [--add-eos]
  curate <input> [-o output] [--min-chars N] [--scrub-hygiene]
  dedup <input> [-o output] [--ngram-size N] [--num-perm N] [--threshold F]
  pack <input> [--seq-len N] [--strategy bfd|obfd|ffd|greedy|bf|wf|spfhp] [--workers N] [--boundary-mode] [--tokenizer builtin-bpe|<path>]
  flux-write <input> <output_dir> [--seq-len N] [--strategy S] [--blocks-per-shard N] [--no-compress] [--hmac-key K] [--tokenizer builtin-bpe|<path>]
  flux-read <shard_dir> [--hmac-key K]
  bench [--docs N] [--seq-len N] [--strategy S] [--workers N]

Inputs: .jsonl, .jsonl.gz, .txt, .txt.gz, .warc, .warc.gz, .parquet.";

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: &[String], value_opts: &[&str]) -> Args {
        let mut positional = Vec::new();
        let mut flags = Vec::new();
        let mut i = 0;
        let mut end_of_flags = false;
        while i < raw.len() {
            let a = &raw[i];
            if end_of_flags {
                positional.push(a.clone());
                i += 1;
                continue;
            }
            if a == "--" {
                // Everything after "--" is positional, so text starting with '-' can be tokenized.
                end_of_flags = true;
                i += 1;
                continue;
            }
            if let Some(name) = a.strip_prefix("--").or_else(|| a.strip_prefix('-')) {
                if let Some((k, v)) = name.split_once('=') {
                    flags.push((k.to_string(), Some(v.to_string())));
                } else if value_opts.contains(&name) && i + 1 < raw.len() {
                    flags.push((name.to_string(), Some(raw[i + 1].clone())));
                    i += 1;
                } else {
                    flags.push((name.to_string(), None));
                }
            } else {
                positional.push(a.clone());
            }
            i += 1;
        }
        Args { positional, flags }
    }

    fn flag(&self, names: &[&str]) -> bool {
        self.flags.iter().any(|(k, _)| names.contains(&k.as_str()))
    }

    fn value(&self, names: &[&str]) -> Option<&str> {
        self.flags
            .iter()
            .find(|(k, _)| names.contains(&k.as_str()))
            .and_then(|(_, v)| v.as_deref())
    }

    fn usize_or(&self, names: &[&str], default: usize) -> Result<usize, String> {
        match self.value(names) {
            Some(v) => v.parse().map_err(|_| format!("invalid integer '{}'", v)),
            None => Ok(default),
        }
    }

    fn f64_or(&self, names: &[&str], default: f64) -> Result<f64, String> {
        match self.value(names) {
            Some(v) => v.parse().map_err(|_| format!("invalid number '{}'", v)),
            None => Ok(default),
        }
    }
}

fn num(x: f64, decimals: usize) -> String {
    format!("{:.*}", decimals, x)
}

fn load_texts(path: &str) -> Result<Vec<String>, String> {
    let recs = read_documents(path, "text")?;
    Ok(recs.into_iter().map(|r| r.text).collect())
}

fn load_bpe(spec: Option<&str>) -> Result<Option<BpeTokenizer>, String> {
    let Some(s) = spec else {
        return Ok(None);
    };
    if s == "simple" {
        return Ok(None);
    }
    if matches!(s, "builtin" | "builtin-bpe" | "bpe") {
        return Ok(Some(BpeTokenizer::builtin()));
    }
    let p = std::path::Path::new(s);
    if p.is_dir() {
        let tj = p.join("tokenizer.json");
        if tj.is_file() {
            return Ok(Some(BpeTokenizer::from_hf_json(tj)?));
        }
        return Ok(Some(BpeTokenizer::from_gpt2_files(
            p.join("vocab.json"),
            p.join("merges.txt"),
        )?));
    }
    Ok(Some(BpeTokenizer::from_hf_json(p)?))
}

fn cmd_policy_check(args: &Args) -> Result<(), String> {
    let gate = args.value(&["gate"]).unwrap_or("all");
    if !matches!(gate, "all" | "curation" | "pack" | "curriculum" | "admission_v2") {
        return Err(format!("unknown gate '{}'", gate));
    }
    if args.positional.len() == 4 {
        let mut v = [0i32; 4];
        for (i, p) in args.positional.iter().enumerate() {
            v[i] = p.parse().map_err(|_| format!("invalid integer '{}'", p))?;
        }
        let mut out = Vec::new();
        if gate == "all" || gate == "curation" {
            let (d, t) = policy::curation_gate(v[0], v[1], v[2], v[3]);
            out.push(format!("{{\"gate\": \"curation\", \"decision\": {}, \"tier\": {}}}", d, t));
        }
        if gate == "all" || gate == "pack" {
            let (a, f) = policy::pack_policy(v[0], v[1], v[2], v[3]);
            out.push(format!("{{\"gate\": \"pack\", \"action\": {}, \"flush_shard\": {}}}", a, f));
        }
        if gate == "all" || gate == "curriculum" {
            let (w, c) = policy::curriculum_gate(v[0], v[1], v[2], v[3]);
            out.push(format!(
                "{{\"gate\": \"curriculum\", \"sample_weight\": {}, \"clip_mode\": {}}}",
                w, c
            ));
        }
        if gate == "all" || gate == "admission_v2" {
            let (a, r) = policy::admission_v2_gate(v[0], v[1], v[2], v[3]);
            out.push(format!(
                "{{\"gate\": \"admission_v2\", \"admission_action\": {}, \"route\": {}}}",
                a, r
            ));
        }
        println!("[{}]", out.join(", "));
        return Ok(());
    }
    if !args.positional.is_empty() {
        return Err("policy-check takes either zero or four integer inputs".to_string());
    }
    let mut checked = 0;
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..2 {
                for d in 0..3 {
                    use shardmill::ffi::*;
                    if d < 2
                        && (unpack_pair(shardmill_curation_gate(a, b, c, d))
                            != policy::curation_gate(a, b, c, d)
                            || unpack_pair(shardmill_pack_policy(a, b, c, d))
                                != policy::pack_policy(a, b, c, d)
                            || unpack_pair(shardmill_curriculum_gate(a, b, c, d))
                                != policy::curriculum_gate(a, b, c, d))
                    {
                        return Err("FFI/policy mismatch".to_string());
                    }
                    if a < 2
                        && b < 2
                        && unpack_pair(shardmill_admission_v2_gate(a, b, c, d))
                            != policy::admission_v2_gate(a, b, c, d)
                    {
                        return Err("FFI/admission_v2 mismatch".to_string());
                    }
                    checked += 1;
                }
            }
        }
    }
    println!(
        "{{\"gate\": {}, \"input_tuples_checked\": {}, \"ffi_parity\": true}}",
        escape_json_str(gate),
        checked
    );
    Ok(())
}

fn cmd_tokenize(args: &Args) -> Result<(), String> {
    let text = args
        .positional
        .first()
        .ok_or("tokenize requires input text")?;
    let tok = load_bpe(Some(args.value(&["tokenizer"]).unwrap_or("builtin-bpe")))?
        .ok_or("BPE tokenizer required")?;
    let ids = tok.encode(text, args.flag(&["add-eos"]));
    let ids_str: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
    println!("{{\"ids\": [{}], \"vocab_size\": {}}}", ids_str.join(", "), tok.vocab_size());
    Ok(())
}

fn cmd_curate(args: &Args) -> Result<(), String> {
    let input = args.positional.first().ok_or("curate requires an input file")?;
    let texts = load_texts(input)?;
    let cfg = CurationConfig {
        min_chars: args.usize_or(&["min-chars"], 32)?,
        scrub_hygiene: args.flag(&["scrub-hygiene"]),
        ..Default::default()
    };
    let report = curate_corpus(&texts, None, &cfg);
    if let Some(out) = args.value(&["o", "output"]) {
        let mut lines: Vec<String> = report
            .records
            .iter()
            .filter(|r| r.kept())
            .map(|r| {
                format!(
                    "{{\"doc_id\": {}, \"tier\": {}, \"text\": {}}}",
                    escape_json_str(&r.doc_id),
                    r.tier,
                    escape_json_str(&r.text)
                )
            })
            .collect();
        if !lines.is_empty() {
            lines.push(String::new());
        }
        std::fs::write(out, lines.join("\n")).map_err(|e| format!("{}: {}", out, e))?;
    }
    let mut reasons: Vec<_> = report.drop_reasons.iter().collect();
    reasons.sort();
    let reasons_json: Vec<String> = reasons
        .iter()
        .map(|(k, v)| format!("{}: {}", escape_json_str(k), v))
        .collect();
    println!("{{");
    println!("  \"total\": {},", report.total);
    println!("  \"kept\": {},", report.kept);
    println!("  \"dropped\": {},", report.dropped);
    println!("  \"high_signal\": {},", report.high_signal);
    println!("  \"standard\": {},", report.standard);
    println!("  \"keep_rate\": {},", num(report.keep_rate(), 4));
    println!("  \"drop_reasons\": {{{}}},", reasons_json.join(", "));
    println!("  \"redactions\": {}", report.redactions);
    println!("}}");
    Ok(())
}

fn cmd_dedup(args: &Args) -> Result<(), String> {
    let input = args.positional.first().ok_or("dedup requires an input file")?;
    let texts = load_texts(input)?;
    let cfg = DedupConfig {
        ngram_size: args.usize_or(&["ngram-size"], 3)?,
        num_perm: args.usize_or(&["num-perm"], 64)?,
        jaccard_threshold: args.f64_or(&["threshold"], 0.80)?,
        ..Default::default()
    };
    let report = deduplicate_documents(&texts, &cfg)?;
    if let Some(out) = args.value(&["o", "output"]) {
        let mut lines: Vec<String> = report
            .kept_indices
            .iter()
            .map(|&i| format!("{{\"text\": {}}}", escape_json_str(&texts[i])))
            .collect();
        if !lines.is_empty() {
            lines.push(String::new());
        }
        std::fs::write(out, lines.join("\n")).map_err(|e| format!("{}: {}", out, e))?;
    }
    println!("{{");
    println!("  \"total\": {},", report.total);
    println!("  \"kept\": {},", report.kept);
    println!("  \"exact_duplicates\": {},", report.exact_duplicates);
    println!("  \"near_duplicates\": {},", report.near_duplicates);
    println!("  \"duplicate_rate\": {}", num(report.duplicate_rate(), 4));
    println!("}}");
    Ok(())
}

fn cmd_pack(args: &Args) -> Result<(), String> {
    let input = args.positional.first().ok_or("pack requires an input file")?;
    let texts = load_texts(input)?;
    let strategy_name = args.value(&["strategy"]).unwrap_or("best_fit_decreasing");
    let strategy = Strategy::parse(strategy_name)
        .ok_or_else(|| format!("unknown strategy '{}'", strategy_name))?;
    let bpe = load_bpe(args.value(&["tokenizer"]))?;
    let opts = PackOptions {
        seq_len: args.usize_or(&["seq-len"], 2048)?,
        strategy,
        boundary_mode: args.flag(&["boundary-mode"]),
        workers: args.usize_or(&["workers"], 1)?,
        ..Default::default()
    };
    let seqs: Vec<Vec<u32>> = match &bpe {
        Some(t) => texts.iter().map(|s| t.encode(s, true)).collect(),
        None => texts.iter().map(|s| simple_tokenize(s, 50_257, 1)).collect(),
    };
    let res = pack_sequences(&seqs, &opts)?;
    let s = &res.stats;
    println!("{{");
    println!("  \"seq_len\": {},", s.seq_len);
    println!("  \"blocks_count\": {},", s.blocks_count);
    println!("  \"docs_packed\": {},", s.docs_packed);
    println!("  \"docs_skipped\": {},", s.docs_skipped);
    println!("  \"docs_split\": {},", s.docs_split);
    println!("  \"total_tokens\": {},", s.total_tokens);
    println!("  \"total_capacity\": {},", s.total_capacity);
    println!("  \"padding_tokens\": {},", s.padding_tokens);
    println!("  \"utilization_pct\": {},", num(s.utilization_pct, 4));
    println!("  \"naive_blocks\": {},", s.naive_blocks);
    println!("  \"naive_padding_tokens\": {},", s.naive_padding_tokens);
    println!("  \"naive_utilization_pct\": {},", num(s.naive_utilization_pct, 4));
    println!("  \"padding_reduction_pct\": {}", num(s.padding_reduction_pct, 4));
    println!("}}");
    Ok(())
}

fn cmd_flux_write(args: &Args) -> Result<(), String> {
    let input = args.positional.first().ok_or("flux-write requires <input> <output_dir>")?;
    let out_dir = args.positional.get(1).ok_or("flux-write requires <input> <output_dir>")?;
    let texts = load_texts(input)?;
    let strategy_name = args.value(&["strategy"]).unwrap_or("obfd");
    let strategy = Strategy::parse(strategy_name)
        .ok_or_else(|| format!("unknown strategy '{}'", strategy_name))?;
    let bpe = load_bpe(Some(args.value(&["tokenizer"]).unwrap_or("builtin-bpe")))?;
    let opts = PackOptions {
        seq_len: args.usize_or(&["seq-len"], 2048)?,
        strategy,
        workers: args.usize_or(&["workers"], 1)?,
        ..Default::default()
    };
    let seqs: Vec<Vec<u32>> = match &bpe {
        Some(t) => texts.iter().map(|s| t.encode(s, true)).collect(),
        None => texts.iter().map(|s| simple_tokenize(s, 50_257, 1)).collect(),
    };
    let pres = pack_sequences(&seqs, &opts)?;
    let bps = args.usize_or(&["blocks-per-shard"], 64)?;
    let compress = !args.flag(&["no-compress"]);
    let key = args.value(&["hmac-key"]).map(|s| s.as_bytes());
    let manifest = write_flux_shards(&pres.blocks, out_dir, bps, compress, key)?;
    println!(
        "{{\"total_shards\": {}, \"total_blocks\": {}, \"total_real_tokens\": {}, \"total_bytes\": {}}}",
        manifest.total_shards, manifest.total_blocks, manifest.total_real_tokens, manifest.total_bytes
    );
    Ok(())
}

fn cmd_flux_read(args: &Args) -> Result<(), String> {
    let shard_dir = args.positional.first().ok_or("flux-read requires <shard_dir>")?;
    let key = args.value(&["hmac-key"]).map(|s| s.as_bytes());
    let reader = ShardReader::open(shard_dir, key, true)?;
    let blocks = reader.read_all_blocks()?;
    let real_tokens: usize = blocks.iter().map(|b| b.real_tokens).sum();
    let first_toks: Vec<String> = blocks
        .first()
        .map(|b| b.tokens.iter().take(16).map(|t| t.to_string()).collect())
        .unwrap_or_default();
    println!(
        "{{\"total_shards\": {}, \"total_blocks\": {}, \"total_real_tokens\": {}, \"first_block_tokens_prefix\": [{}]}}",
        reader.manifest.total_shards,
        blocks.len(),
        real_tokens,
        first_toks.join(", ")
    );
    Ok(())
}

fn cmd_bench(args: &Args) -> Result<(), String> {
    let n = args.usize_or(&["docs"], 500)?;
    let seq_len = args.usize_or(&["seq-len"], 512)?;
    let strategy_name = args.value(&["strategy"]).unwrap_or("obfd");
    let strategy = Strategy::parse(strategy_name).unwrap_or(Strategy::OptimizedBestFitDecreasing);
    let workers = args.usize_or(&["workers"], 1)?;
    let docs: Vec<String> = (0..n)
        .map(|i| {
            format!(
                "Document {}: Deterministic data curation and zero-waste sequence packing \
                 keeps GPU utilization high while isolating cross-document attention boundaries \
                 across shard index {} and topic {}.",
                i,
                i % 37,
                i % 19
            )
        })
        .collect();
    let t0 = Instant::now();
    let crep = curate_corpus(&docs, None, &CurationConfig::default());
    let t1 = Instant::now();
    let kept = crep.kept_texts();
    let drep = deduplicate_documents(&kept, &DedupConfig::default())?;
    let t2 = Instant::now();
    let uniq: Vec<String> = drep.kept_indices.iter().map(|&i| kept[i].clone()).collect();
    let seqs: Vec<Vec<u32>> = uniq.iter().map(|t| simple_tokenize(t, 50_257, 1)).collect();
    let opts = PackOptions {
        seq_len,
        strategy,
        workers,
        ..Default::default()
    };
    let pres = pack_sequences(&seqs, &opts)?;
    let t3 = Instant::now();
    let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1000.0;
    println!("{{");
    println!("  \"docs\": {},", n);
    println!("  \"curate_ms\": {},", num(ms(t0, t1), 2));
    println!("  \"dedup_ms\": {},", num(ms(t1, t2), 2));
    println!("  \"pack_ms\": {},", num(ms(t2, t3), 2));
    println!("  \"kept_after_curation\": {},", crep.kept);
    println!("  \"kept_after_dedup\": {},", drep.kept);
    println!("  \"utilization_pct\": {},", num(pres.stats.utilization_pct, 4));
    println!("  \"naive_utilization_pct\": {},", num(pres.stats.naive_utilization_pct, 4));
    println!("  \"padding_reduction_pct\": {}", num(pres.stats.padding_reduction_pct, 4));
    println!("}}");
    Ok(())
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first() else {
        println!("{}", USAGE);
        return Ok(());
    };
    let args = Args::parse(
        &raw[1..],
        &[
            "o", "output", "min-chars", "ngram-size", "num-perm", "threshold", "seq-len",
            "strategy", "docs", "gate", "tokenizer", "workers", "blocks-per-shard", "hmac-key",
        ],
    );
    match cmd.as_str() {
        "policy-check" => cmd_policy_check(&args),
        "tokenize" => cmd_tokenize(&args),
        "curate" => cmd_curate(&args),
        "dedup" => cmd_dedup(&args),
        "pack" => cmd_pack(&args),
        "flux-write" => cmd_flux_write(&args),
        "flux-read" => cmd_flux_read(&args),
        "bench" => cmd_bench(&args),
        "-h" | "--help" | "help" => {
            println!("{}", USAGE);
            Ok(())
        }
        "--version" | "-V" => {
            println!("shardmill-rs {}", shardmill::VERSION);
            Ok(())
        }
        other => Err(format!("unknown command '{}'\n\n{}", other, USAGE)),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", e);
            ExitCode::FAILURE
        }
    }
}
