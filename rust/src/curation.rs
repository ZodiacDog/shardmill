// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic document curation: quality scoring, boilerplate trimming,
//! optional email/IPv4 hygiene scrubbing, and the SCRAWL-parity curation gate.
//!
//! Exact 1:1 port of "shardmill/curation.py".

use crate::policy::{self, DECISION_KEEP, TIER_HIGH_SIGNAL};
use std::collections::{HashMap, HashSet};

const BOILERPLATE_MARKERS: [&str; 10] = [
    "all rights reserved",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms and conditions",
    "subscribe to our newsletter",
    "accept all cookies",
    "enable javascript",
    "skip to main content",
    "sign up for our",
];

/// Configuration for deterministic document curation.
#[derive(Debug, Clone, PartialEq)]
pub struct CurationConfig {
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_alpha_ratio: f64,
    pub max_symbol_ratio: f64,
    pub max_line_dup_ratio: f64,
    pub max_ngram_dup_ratio: f64,
    pub min_entropy_bits: f64,
    pub trim_boilerplate: bool,
    pub scrub_hygiene: bool,
}

impl Default for CurationConfig {
    fn default() -> Self {
        Self {
            min_chars: 32,
            max_chars: 200_000,
            min_alpha_ratio: 0.50,
            max_symbol_ratio: 0.25,
            max_line_dup_ratio: 0.45,
            max_ngram_dup_ratio: 0.40,
            min_entropy_bits: 2.2,
            trim_boilerplate: true,
            scrub_hygiene: false,
        }
    }
}

/// Measured quality signals for a single document.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentMetrics {
    pub char_count: usize,
    pub word_count: usize,
    pub alpha_ratio: f64,
    pub symbol_ratio: f64,
    pub unique_word_ratio: f64,
    pub line_dup_ratio: f64,
    pub trigram_dup_ratio: f64,
    pub shannon_entropy: f64,
    pub is_boilerplate: bool,
    pub quality_score: f64,
    pub length_bucket: i32,
    pub quality_bucket: i32,
}

/// Decision record for one input document.
#[derive(Debug, Clone, PartialEq)]
pub struct CurationRecord {
    pub doc_index: usize,
    pub doc_id: String,
    pub decision: i32,
    pub tier: i32,
    pub reason: String,
    pub text: String,
    pub metrics: DocumentMetrics,
    pub redactions: usize,
}

impl CurationRecord {
    pub fn kept(&self) -> bool {
        self.decision == DECISION_KEEP
    }
}

/// Aggregate report across a curated batch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CurationReport {
    pub total: usize,
    pub kept: usize,
    pub dropped: usize,
    pub high_signal: usize,
    pub standard: usize,
    pub redactions: usize,
    pub drop_reasons: HashMap<String, usize>,
    pub records: Vec<CurationRecord>,
}

impl CurationReport {
    pub fn keep_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.kept as f64 / self.total as f64
        }
    }

    pub fn kept_texts(&self) -> Vec<String> {
        self.records
            .iter()
            .filter(|r| r.kept())
            .map(|r| r.text.clone())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Python-compatible text helpers
// ---------------------------------------------------------------------------

/// Python "str.isspace" equivalent (differs from Rust for U+001C..U+001F).
pub(crate) fn py_is_space(c: char) -> bool {
    matches!(c, '\u{1c}'..='\u{1f}') || c.is_whitespace()
}

/// Python "str.strip" equivalent.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{0b}'
            | '\u{0c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Python "str.splitlines()" equivalent (without keepends).
pub(crate) fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if is_line_break(c) {
            out.push(&s[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = it.peek() {
                    it.next();
                    end = j + 1;
                }
            }
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python "round(x, 6)" (correctly rounded, ties to even).
pub(crate) fn round6(x: f64) -> f64 {
    let s = format!("{:.6}", x);
    let v: f64 = s.parse().unwrap_or(x);
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn is_ascii_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Python \b boundary: exactly one side is a (Unicode) word character.
fn is_boundary(chars: &[char], pos: usize) -> bool {
    let before = pos > 0 && (chars[pos - 1].is_alphanumeric() || chars[pos - 1] == '_');
    let after = pos < chars.len() && (chars[pos].is_alphanumeric() || chars[pos] == '_');
    before != after
}

fn is_local_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

fn is_domain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '-')
}

/// Match email regex at "start"; returns end index on success.
fn match_email(chars: &[char], start: usize) -> Option<usize> {
    if !is_boundary(chars, start) {
        return None;
    }
    let mut p = start;
    while p < chars.len() && is_local_char(chars[p]) {
        p += 1;
    }
    if p == start || p >= chars.len() || chars[p] != '@' {
        return None;
    }
    let dom_start = p + 1;
    let mut dom_end = dom_start;
    while dom_end < chars.len() && is_domain_char(chars[dom_end]) {
        dom_end += 1;
    }
    // Backtracking: prefer the longest domain, then longest TLD.
    let mut e = dom_end;
    while e > dom_start {
        let mut k = e;
        while k > dom_start && chars[k - 1].is_ascii_alphabetic() {
            k -= 1;
        }
        let max_len = e - k;
        if max_len >= 2 {
            let min_k = e - max_len; // = k
            let mut kk = e - 2;
            loop {
                // chars[kk..e] is the TLD; chars[kk-1] must be '.'
                if kk >= dom_start + 2 && chars[kk - 1] == '.' && is_boundary(chars, e) {
                    return Some(e);
                }
                if kk == min_k || kk == 0 {
                    break;
                }
                kk -= 1;
            }
        }
        e -= 1;
    }
    None
}

fn take_digits(chars: &[char], mut p: usize) -> usize {
    let mut n = 0;
    while p < chars.len() && chars[p].is_ascii_digit() && n < 3 {
        p += 1;
        n += 1;
    }
    n
}

fn match_ipv4(chars: &[char], start: usize) -> Option<usize> {
    if !is_boundary(chars, start) {
        return None;
    }
    let mut p = start;
    for _ in 0..3 {
        let n = take_digits(chars, p);
        if n == 0 {
            return None;
        }
        p += n;
        if p >= chars.len() || chars[p] != '.' {
            return None;
        }
        p += 1;
    }
    let n = take_digits(chars, p);
    if n == 0 {
        return None;
    }
    p += n;
    if is_boundary(chars, p) {
        Some(p)
    } else {
        None
    }
}

fn substitute(
    chars: &[char],
    matcher: fn(&[char], usize) -> Option<usize>,
    repl: &str,
) -> (Vec<char>, usize) {
    let mut out = Vec::with_capacity(chars.len());
    let mut count = 0;
    let mut i = 0;
    while i < chars.len() {
        if let Some(end) = matcher(chars, i) {
            out.extend(repl.chars());
            count += 1;
            i = end;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    (out, count)
}

/// Redact email addresses and IPv4 addresses. Returns (cleaned, redaction_count).
pub fn scrub_hygiene_text(text: &str) -> (String, usize) {
    let chars: Vec<char> = text.chars().collect();
    let (after_email, n_email) = substitute(&chars, match_email, "[REDACTED_EMAIL]");
    let (after_ip, n_ip) = substitute(&after_email, match_ipv4, "[REDACTED_IP]");
    (after_ip.into_iter().collect(), n_email + n_ip)
}

/// Equivalent of the boilerplate line regex (case-insensitive, anchored at start).
fn is_boilerplate_line(line: &str) -> bool {
    let lower = line.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let mut p = 0;
    while p < chars.len() && py_is_space(chars[p]) {
        p += 1;
    }
    let rest: String = chars[p..].iter().collect();
    let starts = |s: &str| rest.starts_with(s);
    if starts("copyright") {
        return true;
    }
    for m in [
        "all rights reserved",
        "cookie policy",
        "privacy policy",
        "terms of service",
        "terms of use",
        "subscribe to",
        "sign in",
        "log in",
        "menu",
        "navigation",
    ] {
        if starts(m) {
            return true;
        }
    }
    if starts("home") {
        let tail: Vec<char> = rest["home".len()..].chars().collect();
        let mut q = 0;
        while q < tail.len() && py_is_space(tail[q]) {
            q += 1;
        }
        return q < tail.len() && tail[q] == '|';
    }
    false
}

/// Remove leading/trailing boilerplate navigation/footer lines.
pub fn trim_boilerplate_lines(text: &str) -> String {
    let lines = py_splitlines(text);
    if lines.is_empty() {
        return String::new();
    }
    let mut start = 0;
    let mut end = lines.len();
    while start < end && (py_strip(lines[start]).is_empty() || is_boilerplate_line(lines[start])) {
        start += 1;
    }
    while end > start
        && (py_strip(lines[end - 1]).is_empty() || is_boilerplate_line(lines[end - 1]))
    {
        end -= 1;
    }
    py_strip(&lines[start..end].join("\n")).to_string()
}

/// Character-level Shannon entropy in bits per character.
pub fn shannon_entropy_bits(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut n = 0usize;
    for c in text.chars() {
        *counts.entry(c).or_insert(0) += 1;
        n += 1;
    }
    let mut ent = 0.0;
    for &c in counts.values() {
        let p = c as f64 / n as f64;
        ent -= p * p.log2();
    }
    ent
}

/// Words matching "[A-Za-z0-9_']+", lowercased.
fn extract_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if is_ascii_word(c) || c == '\'' {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn repetition_ratios(text: &str, words: &[String]) -> (f64, f64) {
    let lines: Vec<String> = py_splitlines(text)
        .iter()
        .map(|l| py_strip(l).to_lowercase())
        .filter(|l| !l.is_empty())
        .collect();
    let line_dup = if lines.len() >= 2 {
        let uniq: HashSet<&String> = lines.iter().collect();
        1.0 - (uniq.len() as f64 / lines.len() as f64)
    } else {
        0.0
    };
    let trigram_dup = if words.len() >= 6 {
        let trigrams: Vec<&[String]> = (0..words.len() - 2).map(|i| &words[i..i + 3]).collect();
        let uniq: HashSet<&[String]> = trigrams.iter().copied().collect();
        1.0 - (uniq.len() as f64 / trigrams.len() as f64)
    } else {
        0.0
    };
    (line_dup, trigram_dup)
}

fn detect_boilerplate(text: &str, line_dup_ratio: f64, trigram_dup_ratio: f64) -> bool {
    let lower = text.to_lowercase();
    let marker_hits = BOILERPLATE_MARKERS
        .iter()
        .filter(|m| lower.contains(*m))
        .count();
    if marker_hits >= 2 {
        return true;
    }
    if marker_hits == 1 && text.chars().count() < 400 {
        return true;
    }
    line_dup_ratio > 0.60 || trigram_dup_ratio > 0.55
}

/// Compute deterministic quality metrics and SCRAWL buckets for a document.
pub fn score_document(text: &str, config: &CurationConfig) -> DocumentMetrics {
    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();
    if char_count == 0 {
        return DocumentMetrics {
            char_count: 0,
            word_count: 0,
            alpha_ratio: 0.0,
            symbol_ratio: 0.0,
            unique_word_ratio: 0.0,
            line_dup_ratio: 0.0,
            trigram_dup_ratio: 0.0,
            shannon_entropy: 0.0,
            is_boilerplate: false,
            quality_score: 0.0,
            length_bucket: 0,
            quality_bucket: 0,
        };
    }
    let alpha = chars.iter().filter(|c| c.is_alphabetic()).count();
    let alnum_or_space = chars
        .iter()
        .filter(|c| c.is_alphanumeric() || py_is_space(**c))
        .count();
    let symbols = char_count - alnum_or_space;
    let alpha_ratio = alpha as f64 / char_count as f64;
    let symbol_ratio = symbols as f64 / char_count as f64;

    let words = extract_words(text);
    let word_count = words.len();
    let unique_word_ratio = if word_count > 0 {
        words.iter().collect::<HashSet<_>>().len() as f64 / word_count as f64
    } else {
        0.0
    };
    let (line_dup_ratio, trigram_dup_ratio) = repetition_ratios(text, &words);
    let entropy = shannon_entropy_bits(text);
    let is_bp = detect_boilerplate(text, line_dup_ratio, trigram_dup_ratio);

    let alpha_component = 1.0f64.min(alpha_ratio / config.min_alpha_ratio.max(1e-6));
    let symbol_component = 0.0f64.max(1.0 - (symbol_ratio / (config.max_symbol_ratio * 2.0).max(1e-6)));
    let vocab_component = if word_count >= 5 {
        1.0f64.min(unique_word_ratio / 0.55)
    } else {
        0.25
    };
    let rep_penalty = line_dup_ratio.max(trigram_dup_ratio);
    let rep_component = 0.0f64.max(1.0 - rep_penalty * 1.4);
    let ent_component = 1.0f64.min(0.0f64.max((entropy - 1.0) / 3.2));

    let mut raw_score = 0.25 * alpha_component
        + 0.15 * symbol_component
        + 0.20 * vocab_component
        + 0.25 * rep_component
        + 0.15 * ent_component;
    if char_count > config.max_chars {
        raw_score *= 0.5;
    }
    if entropy < config.min_entropy_bits && char_count >= config.min_chars {
        raw_score *= 0.5;
    }
    if alpha_ratio < config.min_alpha_ratio * 0.5 {
        raw_score *= 0.4;
    }
    if line_dup_ratio > config.max_line_dup_ratio || trigram_dup_ratio > config.max_ngram_dup_ratio {
        raw_score *= 0.5;
    }

    let quality = 0.0f64.max(1.0f64.min(round6(raw_score)));
    DocumentMetrics {
        char_count,
        word_count,
        alpha_ratio: round6(alpha_ratio),
        symbol_ratio: round6(symbol_ratio),
        unique_word_ratio: round6(unique_word_ratio),
        line_dup_ratio: round6(line_dup_ratio),
        trigram_dup_ratio: round6(trigram_dup_ratio),
        shannon_entropy: round6(entropy),
        is_boilerplate: is_bp,
        quality_score: quality,
        length_bucket: policy::length_bucket(char_count, config.min_chars),
        quality_bucket: policy::quality_bucket(quality),
    }
}

/// Clean, score, and gate a single document through the SCRAWL-parity curation gate.
pub fn curate_document(
    text: &str,
    doc_index: usize,
    doc_id: Option<&str>,
    is_duplicate: bool,
    config: &CurationConfig,
) -> CurationRecord {
    let mut cleaned = if config.trim_boilerplate {
        trim_boilerplate_lines(text)
    } else {
        py_strip(text).to_string()
    };
    let mut redactions = 0;
    if config.scrub_hygiene {
        let (c, n) = scrub_hygiene_text(&cleaned);
        cleaned = c;
        redactions = n;
    }
    let metrics = score_document(&cleaned, config);
    let (decision, tier) = policy::curation_gate(
        metrics.length_bucket,
        metrics.quality_bucket,
        i32::from(metrics.is_boilerplate),
        i32::from(is_duplicate),
    );
    let reason = if decision == DECISION_KEEP {
        if tier == TIER_HIGH_SIGNAL {
            "high_signal"
        } else {
            "standard"
        }
    } else if is_duplicate {
        "duplicate"
    } else if metrics.length_bucket <= 0 {
        "too_short"
    } else if metrics.is_boilerplate {
        "boilerplate"
    } else {
        "low_quality"
    };
    CurationRecord {
        doc_index,
        doc_id: doc_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("doc-{}", doc_index)),
        decision,
        tier,
        reason: reason.to_string(),
        text: cleaned,
        metrics,
        redactions,
    }
}

/// Curate a batch of documents and return an aggregate report.
pub fn curate_corpus(
    documents: &[String],
    doc_ids: Option<&[String]>,
    config: &CurationConfig,
) -> CurationReport {
    let mut report = CurationReport::default();
    for (idx, text) in documents.iter().enumerate() {
        let did = doc_ids
            .and_then(|ids| ids.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("doc-{}", idx));
        let rec = curate_document(text, idx, Some(&did), false, config);
        report.total += 1;
        report.redactions += rec.redactions;
        if rec.kept() {
            report.kept += 1;
            if rec.tier == TIER_HIGH_SIGNAL {
                report.high_signal += 1;
            } else {
                report.standard += 1;
            }
        } else {
            report.dropped += 1;
            *report.drop_reasons.entry(rec.reason.clone()).or_insert(0) += 1;
        }
        report.records.push(rec);
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "Deterministic curation scores each document by alphabetic density, \
        vocabulary richness, repetition, and character entropy before the policy gate decides \
        whether it belongs in the training corpus. Careful filtering improves downstream quality.";

    #[test]
    fn test_splitlines_and_strip() {
        assert_eq!(py_splitlines("a\r\nb\rc\nd"), vec!["a", "b", "c", "d"]);
        assert_eq!(py_splitlines("a\n"), vec!["a"]);
        assert_eq!(py_strip("\u{1c} x \u{85}"), "x");
    }

    #[test]
    fn test_round6_ties_to_even() {
        assert_eq!(round6(0.1234565), 0.123456);
        assert_eq!(round6(1.0 / 3.0), 0.333333);
    }

    #[test]
    fn test_scrub_email_and_ip() {
        let (out, n) = scrub_hygiene_text("mail a.b+c@example.co.uk from 192.168.0.1 now");
        assert_eq!(out, "mail [REDACTED_EMAIL] from [REDACTED_IP] now");
        assert_eq!(n, 2);
        let (out2, n2) = scrub_hygiene_text("no addresses here 1234.1.1.1 or x@y.z");
        assert_eq!(n2, 0);
        assert_eq!(out2, "no addresses here 1234.1.1.1 or x@y.z");
    }

    #[test]
    fn test_trim_boilerplate() {
        let t = "Home | About\nCookie Policy\nReal content line one.\nSecond line.\n\nAll rights reserved 2026\n";
        assert_eq!(trim_boilerplate_lines(t), "Real content line one.\nSecond line.");
        assert_eq!(trim_boilerplate_lines("\n\n"), "");
    }

    #[test]
    fn test_entropy() {
        assert_eq!(shannon_entropy_bits(""), 0.0);
        assert!((shannon_entropy_bits("abab") - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_score_and_curate_good_doc() {
        let cfg = CurationConfig::default();
        let m = score_document(GOOD, &cfg);
        assert!(m.quality_score > 0.55, "score {}", m.quality_score);
        assert!(!m.is_boilerplate);
        let rec = curate_document(GOOD, 0, None, false, &cfg);
        assert!(rec.kept());
        assert_eq!(rec.doc_id, "doc-0");
        let dup = curate_document(GOOD, 1, None, true, &cfg);
        assert!(!dup.kept());
        assert_eq!(dup.reason, "duplicate");
    }

    #[test]
    fn test_short_and_boilerplate_dropped() {
        let cfg = CurationConfig::default();
        let short = curate_document("too short", 0, None, false, &cfg);
        assert_eq!(short.reason, "too_short");
        let cfg_notrim = CurationConfig {
            trim_boilerplate: false,
            ..Default::default()
        };
        let bp = curate_document(
            "Privacy policy and cookie policy for this site, terms of service apply here.",
            1,
            None,
            false,
            &cfg_notrim,
        );
        assert!(bp.metrics.is_boilerplate);
        assert_eq!(bp.reason, "boilerplate");
    }

    #[test]
    fn test_corpus_report_with_scrub() {
        let cfg = CurationConfig {
            scrub_hygiene: true,
            ..Default::default()
        };
        let docs = vec![
            format!("{} Contact editor@example.org.", GOOD),
            "tiny".to_string(),
        ];
        let rep = curate_corpus(&docs, None, &cfg);
        assert_eq!(rep.total, 2);
        assert_eq!(rep.kept, 1);
        assert_eq!(rep.dropped, 1);
        assert_eq!(rep.redactions, 1);
        assert_eq!(rep.drop_reasons.get("too_short"), Some(&1));
        assert!(rep.kept_texts()[0].contains("[REDACTED_EMAIL]"));
    }
}
