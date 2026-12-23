// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic byte-level BPE tokenizer matching `shardmill/tokenizer.py` token-for-token.
//!
//! Supports Hugging Face `tokenizer.json`, GPT-2 `vocab.json` + `merges.txt`,
//! and the self-contained built-in BPE vocabulary.

use crate::json;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Return the standard GPT-2 256-byte to Unicode character bijection.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in 33u8..=126 {
        table[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 161u8..=172 {
        table[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 174u8..=255 {
        table[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0usize..256 {
        if !mapped[b] {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

fn in_ranges(ch: char, ranges: &[(u32, u32)]) -> bool {
    let o = ch as u32;
    ranges
        .binary_search_by(|&(lo, hi)| {
            if o < lo {
                std::cmp::Ordering::Greater
            } else if o > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Unicode letter (regex `\p{L}`), matching `shardmill.tokenizer._is_letter`.
fn is_letter(ch: char) -> bool {
    in_ranges(ch, crate::unicode_tables::LETTER_RANGES)
}

/// Unicode number (regex `\p{N}`), matching `shardmill.tokenizer._is_number`.
fn is_number(ch: char) -> bool {
    in_ranges(ch, crate::unicode_tables::NUMBER_RANGES)
}

/// Unicode White_Space characters matched by the regex crate's `\s`.
fn is_gpt2_space(ch: char) -> bool {
    matches!(
        ch,
        '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// GPT-2 pre-tokenizer matching the reference regex exactly:
///
/// `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
///
/// Identical to `shardmill.tokenizer.pretokenize`.
pub fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut pieces = Vec::new();
    let mut i = 0usize;

    while i < n {
        // 1. Contractions: 's 'd 'm 't 'll 've 're (case-sensitive)
        if chars[i] == '\'' {
            if i + 2 < n {
                let c1 = chars[i + 1];
                let c2 = chars[i + 2];
                if (c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e') {
                    pieces.push(chars[i..i + 3].iter().collect());
                    i += 3;
                    continue;
                }
            }
            if i + 1 < n && matches!(chars[i + 1], 's' | 'd' | 'm' | 't') {
                pieces.push(chars[i..i + 2].iter().collect());
                i += 2;
                continue;
            }
        }

        let ch = chars[i];
        // 2-4. Optional single leading space, then letters, numbers, or other symbols
        let mut j = i;
        if ch == ' ' && i + 1 < n && !is_gpt2_space(chars[i + 1]) {
            j = i + 1;
        }
        if j < n {
            let c = chars[j];
            if is_letter(c) {
                let mut k = j;
                while k < n && is_letter(chars[k]) {
                    k += 1;
                }
                pieces.push(chars[i..k].iter().collect());
                i = k;
                continue;
            }
            if is_number(c) {
                let mut k = j;
                while k < n && is_number(chars[k]) {
                    k += 1;
                }
                pieces.push(chars[i..k].iter().collect());
                i = k;
                continue;
            }
            if !is_gpt2_space(c) {
                let mut k = j;
                while k < n && !is_gpt2_space(chars[k]) && !is_letter(chars[k]) && !is_number(chars[k]) {
                    k += 1;
                }
                pieces.push(chars[i..k].iter().collect());
                i = k;
                continue;
            }
        }

        // 5-6. Whitespace runs
        if is_gpt2_space(ch) {
            let mut k = i;
            while k < n && is_gpt2_space(chars[k]) {
                k += 1;
            }
            if k < n && k - i > 1 {
                // `\s+(?!\S)`: the final whitespace char starts the next piece
                k -= 1;
            }
            pieces.push(chars[i..k].iter().collect());
            i = k;
            continue;
        }

        // Unreachable: every char is a letter, number, whitespace, or symbol.
        pieces.push(ch.to_string());
        i += 1;
    }

    pieces
}

const BUILTIN_BPE_MERGES: &[(&str, &str)] = &[
    ("Ġ", "t"),
    ("h", "e"),
    ("i", "n"),
    ("Ġ", "a"),
    ("e", "r"),
    ("Ġ", "o"),
    ("r", "e"),
    ("o", "n"),
    ("a", "t"),
    ("e", "n"),
    ("Ġ", "th"),
    ("Ġt", "he"),
    ("a", "n"),
    ("i", "t"),
    ("o", "r"),
    ("e", "s"),
    ("i", "s"),
    ("t", "i"),
    ("a", "r"),
    ("a", "l"),
    ("Ġ", "s"),
    ("Ġ", "i"),
    ("i", "ng"),
    ("n", "g"),
    ("e", "d"),
    ("o", "u"),
    ("t", "o"),
    ("Ġ", "c"),
    ("Ġ", "p"),
    ("Ġ", "d"),
    ("Ġ", "f"),
    ("Ġ", "m"),
    ("Ġ", "w"),
    ("Ġ", "b"),
    ("Ġ", "r"),
    ("Ġ", "l"),
    ("Ġ", "in"),
    ("Ġ", "of"),
    ("o", "f"),
    ("Ġ", "to"),
    ("Ġ", "and"),
    ("an", "d"),
    ("Ġa", "nd"),
    ("t", "h"),
    ("Ġth", "e"),
    ("Ġo", "f"),
    ("Ġi", "n"),
    ("Ġt", "o"),
    ("s", "t"),
    ("n", "t"),
    ("r", "o"),
    ("l", "e"),
    ("c", "o"),
    ("d", "e"),
    ("r", "a"),
    ("l", "i"),
    ("n", "e"),
    ("m", "e"),
    ("s", "e"),
    ("c", "e"),
    ("v", "e"),
    ("t", "e"),
    ("o", "m"),
    ("c", "h"),
    ("s", "h"),
    ("p", "r"),
    ("t", "r"),
    ("u", "n"),
    ("a", "s"),
    ("i", "o"),
    ("io", "n"),
    ("ti", "on"),
    ("a", "ti"),
    ("ati", "on"),
    ("Ġ", "for"),
    ("f", "or"),
    ("Ġf", "or"),
    ("Ġ", "is"),
    ("Ġi", "s"),
    ("Ġ", "on"),
    ("Ġo", "n"),
    ("Ġ", "with"),
    ("w", "it"),
    ("wit", "h"),
    ("Ġw", "ith"),
    ("Ġ", "that"),
    ("th", "at"),
    ("Ġth", "at"),
    ("Ġ", "the"),
    ("Ġ", "data"),
    ("d", "at"),
    ("dat", "a"),
    ("Ġd", "ata"),
    ("t", "ok"),
    ("o", "k"),
    ("ok", "en"),
    ("t", "oken"),
    ("Ġ", "token"),
    ("m", "od"),
    ("mod", "el"),
    ("e", "l"),
    ("Ġm", "odel"),
    ("t", "rain"),
    ("tr", "ai"),
    ("a", "i"),
    ("trai", "n"),
    ("train", "ing"),
    ("s", "eq"),
    ("e", "q"),
    ("seq", "u"),
    ("u", "en"),
    ("uen", "ce"),
    ("p", "ac"),
    ("a", "c"),
    ("pac", "k"),
    ("pack", "ing"),
    ("s", "har"),
    ("sh", "ar"),
    ("shar", "d"),
    ("d", "oc"),
    ("o", "c"),
    ("doc", "um"),
    ("u", "m"),
    ("docum", "ent"),
    ("en", "t"),
    ("Ġ", "de"),
    ("Ġd", "e"),
    ("Ġ", "re"),
    ("Ġr", "e"),
    ("Ġ", "co"),
    ("Ġc", "o"),
    ("Ġ", "pr"),
    ("Ġp", "r"),
    ("Ġ", "st"),
    ("Ġs", "t"),
    ("Ġ", "be"),
    ("b", "e"),
    ("Ġb", "e"),
    ("Ġ", "by"),
    ("b", "y"),
    ("Ġb", "y"),
    ("Ġ", "as"),
    ("Ġa", "s"),
    ("Ġ", "at"),
    ("Ġa", "t"),
    ("Ġ", "or"),
    ("Ġo", "r"),
    ("Ġ", "an"),
    ("Ġa", "n"),
    ("Ġ", "it"),
    ("Ġi", "t"),
    ("Ġ", "we"),
    ("w", "e"),
    ("Ġw", "e"),
    ("d", "ef"),
    ("e", "f"),
    ("r", "et"),
    ("ret", "ur"),
    ("u", "r"),
    ("retur", "n"),
    ("i", "mp"),
    ("m", "p"),
    ("imp", "or"),
    ("impor", "t"),
    ("f", "un"),
    ("fun", "c"),
    ("func", "tion"),
    ("Ġ", "0"),
    ("0", "0"),
    ("1", "0"),
    ("2", "0"),
    ("Ċ", "Ċ"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
];

const BUILTIN_SPECIAL_TOKENS: &[&str] = &["<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>"];

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    special_tokens: HashMap<String, u32>,
    special_sorted: Vec<String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    eos_token: String,
}

impl BpeTokenizer {
    pub fn new(
        mut vocab: HashMap<String, u32>,
        merges: Vec<(String, String)>,
        special_tokens: HashMap<String, u32>,
    ) -> Self {
        let mut id_to_token = HashMap::with_capacity(vocab.len() + special_tokens.len());
        for (k, &v) in &vocab {
            id_to_token.insert(v, k.clone());
        }
        for (tok, &tid) in &special_tokens {
            vocab.entry(tok.clone()).or_insert(tid);
            id_to_token.entry(tid).or_insert_with(|| tok.clone());
        }
        let mut bpe_ranks = HashMap::with_capacity(merges.len());
        for (rank, pair) in merges.into_iter().enumerate() {
            bpe_ranks.insert(pair, rank);
        }
        let mut special_sorted: Vec<String> = special_tokens.keys().cloned().collect();
        special_sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let byte_encoder = bytes_to_unicode();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(ch, b as u8);
        }

        Self {
            vocab,
            id_to_token,
            bpe_ranks,
            special_tokens,
            special_sorted,
            byte_encoder,
            byte_decoder,
            eos_token: "<|endoftext|>".to_string(),
        }
    }

    /// Build the self-contained deterministic byte-level BPE tokenizer matching Python.
    pub fn builtin() -> Self {
        let byte_encoder = bytes_to_unicode();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (b, &ch) in byte_encoder.iter().enumerate() {
            vocab.insert(ch.to_string(), b as u32);
        }
        let mut next_id = 256u32;
        let mut valid_merges = Vec::new();
        for &(a, b) in BUILTIN_BPE_MERGES {
            if vocab.contains_key(a) && vocab.contains_key(b) {
                let merged = format!("{a}{b}");
                if let std::collections::hash_map::Entry::Vacant(e) = vocab.entry(merged) {
                    e.insert(next_id);
                    next_id += 1;
                }
                valid_merges.push((a.to_string(), b.to_string()));
            }
        }
        let mut specials = HashMap::new();
        for &tok in BUILTIN_SPECIAL_TOKENS {
            vocab.insert(tok.to_string(), next_id);
            specials.insert(tok.to_string(), next_id);
            next_id += 1;
        }
        Self::new(vocab, valid_merges, specials)
    }

    /// Load a Hugging Face `tokenizer.json` (BPE model).
    pub fn from_hf_json<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| e.to_string())?;
        let val = json::parse_json(&text)?;
        let root = val
            .as_object()
            .ok_or_else(|| "tokenizer.json root must be an object".to_string())?;
        let model = root
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "tokenizer.json missing model object".to_string())?;
        if let Some(mtype) = model.get("type").and_then(|v| v.as_str()) {
            if mtype != "BPE" {
                return Err(format!("Unsupported tokenizer model type: {mtype} (expected BPE)"));
            }
        }
        let mut vocab = HashMap::new();
        if let Some(vmap) = model.get("vocab").and_then(|v| v.as_object()) {
            for (k, v) in vmap {
                if let Some(id) = v.as_u64() {
                    vocab.insert(k.clone(), id as u32);
                }
            }
        }
        let mut merges = Vec::new();
        if let Some(marr) = model.get("merges").and_then(|v| v.as_array()) {
            for item in marr {
                if let Some(s) = item.as_str() {
                    let parts: Vec<&str> = s.split(' ').collect();
                    if parts.len() == 2 {
                        merges.push((parts[0].to_string(), parts[1].to_string()));
                    }
                } else if let Some(pair) = item.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.push((a.to_string(), b.to_string()));
                        }
                    }
                }
            }
        }
        let mut specials = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added {
                if let Some(obj) = entry.as_object() {
                    if let (Some(content), Some(id)) = (
                        obj.get("content").and_then(|v| v.as_str()),
                        obj.get("id").and_then(|v| v.as_u64()),
                    ) {
                        vocab.insert(content.to_string(), id as u32);
                        if obj.get("special").and_then(|v| v.as_bool()).unwrap_or(false) {
                            specials.insert(content.to_string(), id as u32);
                        }
                    }
                }
            }
        }
        Ok(Self::new(vocab, merges, specials))
    }

    /// Load classic GPT-2 `vocab.json` + `merges.txt`.
    pub fn from_gpt2_files<P: AsRef<Path>>(vocab_path: P, merges_path: P) -> Result<Self, String> {
        let vtext = fs::read_to_string(vocab_path.as_ref()).map_err(|e| e.to_string())?;
        let val = json::parse_json(&vtext)?;
        let vmap = val
            .as_object()
            .ok_or_else(|| "vocab.json must be a JSON object".to_string())?;
        let mut vocab = HashMap::with_capacity(vmap.len());
        for (k, v) in vmap {
            if let Some(id) = v.as_u64() {
                vocab.insert(k.clone(), id as u32);
            }
        }
        let mtext = fs::read_to_string(merges_path.as_ref()).map_err(|e| e.to_string())?;
        let mut merges = Vec::new();
        for line in mtext.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = s.split(' ').collect();
            if parts.len() == 2 {
                merges.push((parts[0].to_string(), parts[1].to_string()));
            }
        }
        let mut specials = HashMap::new();
        if let Some(&id) = vocab.get("<|endoftext|>") {
            specials.insert("<|endoftext|>".to_string(), id);
        }
        Ok(Self::new(vocab, merges, specials))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn eos_id(&self) -> u32 {
        if let Some(&id) = self.vocab.get(&self.eos_token) {
            return id;
        }
        if let Some(&id) = self.vocab.get("<|eos|>") {
            return id;
        }
        if let Some(&id) = self.vocab.get("</s>") {
            return id;
        }
        self.vocab.values().copied().max().unwrap_or(0)
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        while word.len() > 1 {
            let mut best_rank: Option<usize> = None;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..word.len() - 1 {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = self.bpe_ranks.get(&pair) {
                    if best_rank.is_none_or(|br| r < br) {
                        best_rank = Some(r);
                        best_pair = Some(pair);
                    }
                }
            }
            let Some((a, b)) = best_pair else {
                break;
            };
            let merged = format!("{a}{b}");
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    new_word.push(merged.clone());
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
        }
        word
    }

    fn split_special<'a>(&self, text: &'a str) -> Vec<(bool, &'a str)> {
        if self.special_sorted.is_empty() {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![(false, text)]
            };
        }
        let mut segments = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut buf_start = 0usize;
        while i < n {
            let rest = &text[i..];
            let mut matched: Option<&str> = None;
            for sp in &self.special_sorted {
                if rest.starts_with(sp.as_str()) {
                    matched = Some(&text[i..i + sp.len()]);
                    break;
                }
            }
            if let Some(m) = matched {
                if i > buf_start {
                    segments.push((false, &text[buf_start..i]));
                }
                segments.push((true, m));
                i += m.len();
                buf_start = i;
            } else {
                // Advance by one UTF-8 character
                let ch = rest.chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        if buf_start < n {
            segments.push((false, &text[buf_start..n]));
        }
        segments
    }

    pub fn encode(&self, text: &str, add_eos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        for (is_special, seg) in self.split_special(text) {
            if is_special {
                if let Some(&tid) = self.special_tokens.get(seg) {
                    ids.push(tid);
                }
                continue;
            }
            for piece in pretokenize(seg) {
                let mut byte_str = String::with_capacity(piece.len() * 2);
                for b in piece.as_bytes() {
                    byte_str.push(self.byte_encoder[*b as usize]);
                }
                for bpe_tok in self.bpe(&byte_str) {
                    if let Some(&tid) = self.vocab.get(&bpe_tok) {
                        ids.push(tid);
                    } else {
                        for ch in bpe_tok.chars() {
                            if let Some(&btid) = self.vocab.get(&ch.to_string()) {
                                ids.push(btid);
                            }
                        }
                    }
                }
            }
        }
        if add_eos {
            ids.push(self.eos_id());
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut chunks = Vec::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        for &tid in ids {
            let Some(tok) = self.id_to_token.get(&tid) else {
                continue;
            };
            if self.special_tokens.contains_key(tok) {
                if !byte_buf.is_empty() {
                    chunks.push(String::from_utf8_lossy(&byte_buf).into_owned());
                    byte_buf.clear();
                }
                chunks.push(tok.clone());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    byte_buf.push(b);
                }
            }
        }
        if !byte_buf.is_empty() {
            chunks.push(String::from_utf8_lossy(&byte_buf).into_owned());
        }
        chunks.concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_bpe_roundtrip() {
        let tok = BpeTokenizer::builtin();
        assert!(tok.vocab_size() > 300);
        let text = "Deterministic sequence packing for the data model! Isn't it 100% real?
<|endoftext|>";
        let ids = tok.encode(text, false);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn test_pretokenize_contractions_and_unicode() {
        let pieces = pretokenize("We're packing 42 shards — café!");
        assert_eq!(pieces[0], "We");
        assert_eq!(pieces[1], "'re");
    }
}
