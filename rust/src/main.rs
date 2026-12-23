// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! "shardmill-rs" command-line interface.

use shardmill::curation::{curate_corpus, CurationConfig};
use shardmill::dedup::{deduplicate_documents, DedupConfig};
use shardmill::json::{escape_json_str, parse_json, JsonValue};
use shardmill::packing::{pack_sequences, simple_tokenize, PackOptions, Strategy};
use shardmill::policy;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "shardmill-rs <command> [options]

Commands:
  policy-check [--gate curation|pack|curriculum] [a b c d]
        Evaluate a policy gate (four integer inputs), or exhaustively compare all
        inputs against the reference tables when no inputs are given.
  curate <input> [-o output] [--min-chars N] [--scrub-hygiene]
  dedup <input> [-o output] [--ngram-size N] [--num-perm N] [--threshold F]
  pack <input> [--seq-len N] [--strategy best_fit_decreasing|greedy_fit] [--boundary-mode]
  bench [--docs N] [--seq-len N]

Inputs are .jsonl (one {\"text\": ...} object or string per line) or plain text (one doc per line).";

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: &[String], value_opts: &[&str]) -> Args {
        let mut positional = Vec::new();
        let mut flags = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            let a = &raw[i];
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
    let content = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
    let jsonl = path.to_lowercase().ends_with(".jsonl");
    let mut texts = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if jsonl {
            match parse_json(line)? {
                JsonValue::Str(s) => texts.push(s),
                obj @ JsonValue::Object(_) => {
                    let t = obj
                        .as_object()
                        .and_then(|m| m.get("text"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "jsonl object missing string 'text'".to_string())?;
                    texts.push(t.to_string());
                }
                _ => return Err("jsonl line must be an object or string".to_string()),
            }
        } else {
            texts.push(line.to_string());
        }
    }
    Ok(texts)
}

fn cmd_policy_check(args: &Args) -> Result<(), String> {
    let gate = args.value(&["gate"]).unwrap_or("all");
    if !matches!(gate, "all" | "curation" | "pack" | "curriculum") {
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
        println!("[{}]", out.join(", "));
        return Ok(());
    }
    if !args.positional.is_empty() {
        return Err("policy-check takes either zero or four integer inputs".to_string());
    }
    // Exhaustive self-consistency: FFI exports must equal the Rust policy functions.
    let mut checked = 0;
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..2 {
                for d in 0..2 {
                    use shardmill::ffi::*;
                    if unpack_pair(shardmill_curation_gate(a, b, c, d)) != policy::curation_gate(a, b, c, d)
                        || unpack_pair(shardmill_pack_policy(a, b, c, d)) != policy::pack_policy(a, b, c, d)
                        || unpack_pair(shardmill_curriculum_gate(a, b, c, d))
                            != policy::curriculum_gate(a, b, c, d)
                    {
                        return Err("FFI/policy mismatch".to_string());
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
    let opts = PackOptions {
        seq_len: args.usize_or(&["seq-len"], 2048)?,
        strategy,
        boundary_mode: args.flag(&["boundary-mode"]),
        ..Default::default()
    };
    let seqs: Vec<Vec<u32>> = texts.iter().map(|t| simple_tokenize(t, 50_257, 1)).collect();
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

fn cmd_bench(args: &Args) -> Result<(), String> {
    let n = args.usize_or(&["docs"], 500)?;
    let seq_len = args.usize_or(&["seq-len"], 512)?;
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
            "strategy", "docs", "gate",
        ],
    );
    match cmd.as_str() {
        "policy-check" => cmd_policy_check(&args),
        "curate" => cmd_curate(&args),
        "dedup" => cmd_dedup(&args),
        "pack" => cmd_pack(&args),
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
