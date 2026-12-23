// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Input readers for JSONL, plain text, Gzip (.gz), Common Crawl WARC/WET, and Parquet files.

use crate::json::{parse_json, JsonValue};
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct DocumentRecord {
    pub text: String,
    pub doc_id: String,
    pub source: String,
}

pub fn detect_format(path: &Path) -> &'static str {
    let mut name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".gz") {
        name.truncate(name.len() - 3);
    }
    if name.ends_with(".jsonl") || name.ends_with(".ndjson") {
        "jsonl"
    } else if name.ends_with(".warc") || name.ends_with(".wet") {
        "warc"
    } else if name.ends_with(".parquet") || name.ends_with(".pq") {
        "parquet"
    } else {
        "txt"
    }
}

fn strip_html(raw: &str) -> String {
    // Strip <script>, <style>, <noscript> blocks and HTML tags
    let mut out = String::with_capacity(raw.len());
    let lower = raw.to_ascii_lowercase();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'<' {
            let rest_lower = &lower[i..];
            if rest_lower.starts_with("<script") {
                if let Some(end) = rest_lower.find("</script>") {
                    i += end + 9;
                    out.push(' ');
                    continue;
                }
            } else if rest_lower.starts_with("<style") {
                if let Some(end) = rest_lower.find("</style>") {
                    i += end + 8;
                    out.push(' ');
                    continue;
                }
            } else if rest_lower.starts_with("<noscript") {
                if let Some(end) = rest_lower.find("</noscript>") {
                    i += end + 11;
                    out.push(' ');
                    continue;
                }
            }
            if let Some(close) = raw[i..].find('>') {
                i += close + 1;
                out.push(' ');
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    let lines: Vec<String> = decoded
        .lines()
        .map(|ln| ln.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|ln| !ln.is_empty())
        .collect();
    lines.join("\n")
}

fn read_jsonl<R: BufRead>(
    reader: R,
    source: &str,
    text_field: &str,
) -> Result<Vec<DocumentRecord>, String> {
    let mut docs = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match parse_json(trimmed)? {
            JsonValue::Str(s) => docs.push(DocumentRecord {
                text: s,
                doc_id: format!("{source}:{idx}"),
                source: source.to_string(),
            }),
            JsonValue::Object(map) => {
                let text = map
                    .get(text_field)
                    .and_then(|v| v.as_str())
                    .or_else(|| map.get("text").and_then(|v| v.as_str()))
                    .or_else(|| map.get("content").and_then(|v| v.as_str()))
                    .or_else(|| map.get("document").and_then(|v| v.as_str()))
                    .ok_or_else(|| format!("{source}:{idx}: JSON object missing '{text_field}'"))?;
                let doc_id = map
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("{source}:{idx}"));
                docs.push(DocumentRecord {
                    text: text.to_string(),
                    doc_id,
                    source: source.to_string(),
                });
            }
            _ => return Err(format!("{source}:{idx}: JSONL line must be object or string")),
        }
    }
    Ok(docs)
}

fn read_txt<R: BufRead>(reader: R, source: &str) -> Result<Vec<DocumentRecord>, String> {
    let mut docs = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            docs.push(DocumentRecord {
                text: trimmed.to_string(),
                doc_id: format!("{source}:{idx}"),
                source: source.to_string(),
            });
        }
    }
    Ok(docs)
}

fn read_warc<R: BufRead>(mut reader: R, source: &str) -> Result<Vec<DocumentRecord>, String> {
    let mut docs = Vec::new();
    let mut line_buf = Vec::new();
    let mut idx = 0usize;

    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if !line_buf.starts_with(b"WARC/") {
            continue;
        }
        let mut headers: HashMap<String, String> = HashMap::new();
        loop {
            line_buf.clear();
            let hn = reader.read_until(b'\n', &mut line_buf).map_err(|e| e.to_string())?;
            if hn == 0 || line_buf == b"\r\n" || line_buf == b"\n" {
                break;
            }
            let s = String::from_utf8_lossy(&line_buf);
            if let Some((k, v)) = s.trim().split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let content_len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut payload = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut payload).map_err(|e| e.to_string())?;
        }
        let warc_type = headers
            .get("warc-type")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let rec_id = headers
            .get("warc-record-id")
            .cloned()
            .unwrap_or_else(|| format!("{source}:{idx}"));

        if warc_type == "conversion" {
            let text = String::from_utf8_lossy(&payload).trim().to_string();
            if !text.is_empty() {
                docs.push(DocumentRecord {
                    text,
                    doc_id: rec_id,
                    source: source.to_string(),
                });
                idx += 1;
            }
        } else if warc_type == "response" {
            let sep_pos = payload
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|p| (p, 4usize))
                .or_else(|| payload.windows(2).position(|w| w == b"\n\n").map(|p| (p, 2usize)));
            if let Some((pos, sep_len)) = sep_pos {
                let head = String::from_utf8_lossy(&payload[..pos]).to_ascii_lowercase();
                let is_text = head.contains("content-type: text/") || !head.contains("content-type:");
                if is_text {
                    let body = String::from_utf8_lossy(&payload[pos + sep_len..]);
                    let text = strip_html(&body);
                    if !text.is_empty() {
                        docs.push(DocumentRecord {
                            text,
                            doc_id: rec_id,
                            source: source.to_string(),
                        });
                        idx += 1;
                    }
                }
            }
        }
    }
    Ok(docs)
}

/// Read documents from a JSONL, TXT, Gzip, Common Crawl WARC/WET, or Parquet file.
pub fn read_documents<P: AsRef<Path>>(
    path: P,
    text_field: &str,
) -> Result<Vec<DocumentRecord>, String> {
    let p = path.as_ref();
    let source = p.to_string_lossy().to_string();
    let fmt = detect_format(p);
    if fmt == "parquet" {
        let docs = crate::parquet::read_parquet_documents(p, text_field, "id")?;
        return Ok(docs
            .into_iter()
            .map(|d| DocumentRecord {
                doc_id: d.doc_id.unwrap_or_else(|| format!("{source}:{}", d.row_index)),
                text: d.text,
                source: source.clone(),
            })
            .collect());
    }
    let is_gz = p
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().ends_with(".gz"))
        .unwrap_or(false);
    let file = File::open(p).map_err(|e| format!("{source}: {e}"))?;
    if is_gz {
        let reader = BufReader::new(GzDecoder::new(file));
        match fmt {
            "jsonl" => read_jsonl(reader, &source, text_field),
            "warc" => read_warc(reader, &source),
            _ => read_txt(reader, &source),
        }
    } else {
        let reader = BufReader::new(file);
        match fmt {
            "jsonl" => read_jsonl(reader, &source, text_field),
            "warc" => read_warc(reader, &source),
            _ => read_txt(reader, &source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_read_warc_conversion_and_response() {
        let wet_body = "Deterministic corpus curation removes low-signal boilerplate text.";
        let html_body = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html><body><p>Hello WARC world!</p></body></html>";
        let warc = format!(
            "WARC/1.0\r\nWARC-Type: conversion\r\nWARC-Record-ID: <urn:1>\r\nContent-Length: {}\r\n\r\n{}\r\n\r\n\
             WARC/1.0\r\nWARC-Type: response\r\nWARC-Record-ID: <urn:2>\r\nContent-Length: {}\r\n\r\n{}\r\n\r\n",
            wet_body.len(),
            wet_body,
            html_body.len(),
            html_body
        );
        let docs = read_warc(BufReader::new(Cursor::new(warc.into_bytes())), "test.warc").unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].text, wet_body);
        assert_eq!(docs[1].text, "Hello WARC world!");
    }
}
