// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Native Apache Parquet reader for text columns (no external Parquet dependency).
//!
//! Supported:
//! - Flat columns (no nested groups, lists, or maps) of BYTE_ARRAY, INT32, or INT64,
//!   required or optional (definition levels).
//! - PLAIN values, dictionary encoding (PLAIN_DICTIONARY and RLE_DICTIONARY), and
//!   DELTA_BYTE_ARRAY / DELTA_LENGTH_BYTE_ARRAY for BYTE_ARRAY columns.
//! - Data page v1 and data page v2.
//! - Codecs: uncompressed, Snappy, Gzip, LZ4 raw, Zstandard, and Brotli.
//!
//! Encrypted files, nested schemas, and the deprecated LZ4 Hadoop frame codec return
//! a clear error instead of silently misreading data.

use flate2::read::MultiGzDecoder;
use std::io::Read;

// ---------------------------------------------------------------------------
// Thrift compact protocol
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum TValue {
    Bool(bool),
    Int(i64),
    Binary(Vec<u8>),
    List(Vec<TValue>),
    Struct(Vec<(i16, TValue)>),
}

impl TValue {
    fn field(&self, id: i16) -> Option<&TValue> {
        match self {
            TValue::Struct(fields) => fields.iter().find(|(fid, _)| *fid == id).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            TValue::Int(v) => Some(*v),
            _ => None,
        }
    }
    fn as_list(&self) -> Option<&[TValue]> {
        match self {
            TValue::List(v) => Some(v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<String> {
        match self {
            TValue::Binary(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
}

struct ThriftReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ThriftReader<'a> {
    fn byte(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("parquet: truncated thrift metadata")?;
        self.pos += 1;
        Ok(b)
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut shift = 0u32;
        let mut out = 0u64;
        loop {
            let b = self.byte()?;
            out |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift > 63 {
                return Err("parquet: thrift varint too long".to_string());
            }
        }
    }

    fn zigzag(&mut self) -> Result<i64, String> {
        let n = self.varint()?;
        Ok(((n >> 1) as i64) ^ -((n & 1) as i64))
    }

    fn read_value(&mut self, ttype: u8, depth: usize) -> Result<TValue, String> {
        if depth > 32 {
            return Err("parquet: thrift nesting too deep".to_string());
        }
        match ttype {
            1 => Ok(TValue::Bool(true)),
            2 => Ok(TValue::Bool(false)),
            3 => Ok(TValue::Int(self.byte()? as i8 as i64)),
            4 | 5 | 6 => Ok(TValue::Int(self.zigzag()?)),
            7 => {
                let end = self.pos + 8;
                let s = self.buf.get(self.pos..end).ok_or("parquet: truncated double")?;
                let mut arr = [0u8; 8];
                arr.copy_from_slice(s);
                self.pos = end;
                Ok(TValue::Int(0))
            }
            8 => {
                let len = self.varint()? as usize;
                let end = self.pos.checked_add(len).ok_or("parquet: binary overflow")?;
                let s = self.buf.get(self.pos..end).ok_or("parquet: truncated binary")?;
                self.pos = end;
                Ok(TValue::Binary(s.to_vec()))
            }
            9 | 10 => {
                let header = self.byte()?;
                let mut size = (header >> 4) as usize;
                let etype = header & 0x0f;
                if size == 15 {
                    size = self.varint()? as usize;
                }
                let mut items = Vec::with_capacity(size.min(1 << 16));
                for _ in 0..size {
                    items.push(self.read_value(etype, depth + 1)?);
                }
                Ok(TValue::List(items))
            }
            11 => {
                let size = self.varint()? as usize;
                let mut items = Vec::new();
                if size > 0 {
                    let kv = self.byte()?;
                    let ktype = kv >> 4;
                    let vtype = kv & 0x0f;
                    for _ in 0..size {
                        items.push(self.read_value(ktype, depth + 1)?);
                        items.push(self.read_value(vtype, depth + 1)?);
                    }
                }
                Ok(TValue::List(items))
            }
            12 => Ok(TValue::Struct(self.read_struct(depth + 1)?)),
            other => Err(format!("parquet: unknown thrift type {other}")),
        }
    }

    fn read_struct(&mut self, depth: usize) -> Result<Vec<(i16, TValue)>, String> {
        let mut fields = Vec::new();
        let mut last_id: i16 = 0;
        loop {
            let header = self.byte()?;
            if header == 0 {
                return Ok(fields);
            }
            let delta = header >> 4;
            let ttype = header & 0x0f;
            let fid = if delta == 0 {
                self.zigzag()? as i16
            } else {
                last_id + delta as i16
            };
            last_id = fid;
            let value = self.read_value(ttype, depth)?;
            fields.push((fid, value));
        }
    }
}

fn parse_thrift_struct(buf: &[u8]) -> Result<(TValue, usize), String> {
    let mut r = ThriftReader { buf, pos: 0 };
    let fields = r.read_struct(0)?;
    Ok((TValue::Struct(fields), r.pos))
}

// ---------------------------------------------------------------------------
// Decompression
// ---------------------------------------------------------------------------

fn decompress(codec: i64, data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    match codec {
        0 => Ok(data.to_vec()),
        1 => snap::raw::Decoder::new()
            .decompress_vec(data)
            .map_err(|e| format!("parquet: snappy decompression failed: {e}")),
        2 => {
            let mut out = Vec::with_capacity(expected);
            MultiGzDecoder::new(data)
                .read_to_end(&mut out)
                .map_err(|e| format!("parquet: gzip decompression failed: {e}"))?;
            Ok(out)
        }
        4 => {
            let mut out = Vec::with_capacity(expected);
            brotli::Decompressor::new(data, 4096)
                .read_to_end(&mut out)
                .map_err(|e| format!("parquet: brotli decompression failed: {e}"))?;
            Ok(out)
        }
        5 => {
            let mut out = Vec::with_capacity(expected);
            lz4_flex::frame::FrameDecoder::new(data)
                .read_to_end(&mut out)
                .map_err(|e| format!("parquet: lz4 decompression failed: {e}"))?;
            Ok(out)
        }
        6 => zstd::stream::decode_all(data).map_err(|e| format!("parquet: zstd decompression failed: {e}")),
        7 => lz4_flex::block::decompress(data, expected)
            .map_err(|e| format!("parquet: lz4_raw decompression failed: {e}")),
        other => Err(format!("parquet: unsupported compression codec id {other}")),
    }
}

// ---------------------------------------------------------------------------
// Level and value decoding
// ---------------------------------------------------------------------------

fn read_uvarint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut shift = 0u32;
    let mut out = 0u64;
    loop {
        let b = *buf.get(*pos).ok_or("parquet: truncated varint")?;
        *pos += 1;
        out |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift > 63 {
            return Err("parquet: varint too long".to_string());
        }
    }
}

fn bit_width(max_value: u32) -> u8 {
    (32 - max_value.leading_zeros()) as u8
}

/// Decode the RLE / bit-packing hybrid encoding used for definition levels and
/// dictionary indices. Returns the decoded values and the number of bytes consumed.
fn decode_rle_hybrid(buf: &[u8], bit_width: u8, max_values: usize) -> Result<(Vec<u32>, usize), String> {
    let mut pos = 0usize;
    let mut out: Vec<u32> = Vec::new();
    while out.len() < max_values {
        if pos >= buf.len() {
            break;
        }
        let header = read_uvarint(buf, &mut pos)?;
        if header & 1 == 0 {
            // RLE run
            let count = (header >> 1) as usize;
            let nbytes = bit_width.div_ceil(8) as usize;
            let mut value = 0u32;
            for i in 0..nbytes {
                let b = *buf.get(pos + i).ok_or("parquet: truncated RLE value")?;
                value |= (b as u32) << (8 * i);
            }
            pos += nbytes;
            for _ in 0..count {
                out.push(value);
            }
        } else {
            // Bit-packed run: (header >> 1) groups of 8 values
            let groups = (header >> 1) as usize;
            let count = groups * 8;
            let nbytes = groups * bit_width as usize;
            let packed = buf.get(pos..pos + nbytes).ok_or("parquet: truncated bit-packed run")?;
            pos += nbytes;
            if bit_width == 0 {
                out.extend(std::iter::repeat(0u32).take(count));
                continue;
            }
            let mut bitpos = 0usize;
            for _ in 0..count {
                let mut value = 0u32;
                for b in 0..bit_width as usize {
                    let byte = packed[bitpos >> 3];
                    let bit = (byte >> (bitpos & 7)) & 1;
                    value |= (bit as u32) << b;
                    bitpos += 1;
                }
                out.push(value);
            }
        }
    }
    out.truncate(max_values);
    Ok((out, pos))
}

fn decode_delta_binary_packed(buf: &[u8], pos: &mut usize) -> Result<Vec<i64>, String> {
    let _block_size = read_uvarint(buf, pos)?;
    let miniblocks = read_uvarint(buf, pos)? as usize;
    let total = read_uvarint(buf, pos)? as usize;
    let first = {
        let n = read_uvarint(buf, pos)?;
        ((n >> 1) as i64) ^ -((n & 1) as i64)
    };
    let mut values = Vec::with_capacity(total);
    values.push(first);
    if miniblocks == 0 {
        return Err("parquet: delta block has zero miniblocks".to_string());
    }
    let per_miniblock = (_block_size as usize) / miniblocks;
    let mut prev = first;
    while values.len() < total {
        let min_delta = {
            let n = read_uvarint(buf, pos)?;
            ((n >> 1) as i64) ^ -((n & 1) as i64)
        };
        let widths = buf
            .get(*pos..*pos + miniblocks)
            .ok_or("parquet: truncated delta miniblock widths")?
            .to_vec();
        *pos += miniblocks;
        for w in widths {
            let nbytes = per_miniblock * w as usize / 8;
            let packed = buf.get(*pos..*pos + nbytes).ok_or("parquet: truncated delta miniblock")?;
            *pos += nbytes;
            let mut bitpos = 0usize;
            for _ in 0..per_miniblock {
                let mut v = 0u64;
                for b in 0..w as usize {
                    let bit = (packed[bitpos >> 3] >> (bitpos & 7)) & 1;
                    v |= (bit as u64) << b;
                    bitpos += 1;
                }
                prev = prev.wrapping_add(min_delta).wrapping_add(v as i64);
                if values.len() < total {
                    values.push(prev);
                }
            }
            if values.len() >= total {
                break;
            }
        }
    }
    Ok(values)
}

/// Decode non-null BYTE_ARRAY/INT32/INT64 values in the given encoding.
fn decode_plain_values(buf: &[u8], encoding: i64, count: usize, ptype: i64) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    match (encoding, ptype) {
        (0, 6) => {
            for _ in 0..count {
                let lb = buf.get(pos..pos + 4).ok_or("parquet: truncated PLAIN length")?;
                let len = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                pos += 4;
                let v = buf.get(pos..pos + len).ok_or("parquet: truncated PLAIN byte array")?;
                out.push(v.to_vec());
                pos += len;
            }
        }
        (0, 1) => {
            for _ in 0..count {
                let v = buf.get(pos..pos + 4).ok_or("parquet: truncated PLAIN int32")?;
                out.push(v.to_vec());
                pos += 4;
            }
        }
        (0, 2) => {
            for _ in 0..count {
                let v = buf.get(pos..pos + 8).ok_or("parquet: truncated PLAIN int64")?;
                out.push(v.to_vec());
                pos += 8;
            }
        }
        (6, 6) => {
            // DELTA_LENGTH_BYTE_ARRAY
            let mut p = 0usize;
            let lens = decode_delta_binary_packed(buf, &mut p)?;
            for len in lens.into_iter().take(count) {
                let len = len as usize;
                let v = buf.get(p..p + len).ok_or("parquet: truncated delta-length bytes")?;
                out.push(v.to_vec());
                p += len;
            }
        }
        (7, 6) => {
            // DELTA_BYTE_ARRAY: prefix lengths, suffix lengths, concatenated suffixes
            let mut p = 0usize;
            let prefixes = decode_delta_binary_packed(buf, &mut p)?;
            let suffixes = decode_delta_binary_packed(buf, &mut p)?;
            let mut prev: Vec<u8> = Vec::new();
            for i in 0..count {
                let plen = *prefixes.get(i).ok_or("parquet: delta prefix missing")? as usize;
                let slen = *suffixes.get(i).ok_or("parquet: delta suffix missing")? as usize;
                let suffix = buf.get(p..p + slen).ok_or("parquet: truncated delta suffix")?;
                p += slen;
                let mut v = prev.get(..plen).ok_or("parquet: invalid delta prefix")?.to_vec();
                v.extend_from_slice(suffix);
                out.push(v.clone());
                prev = v;
            }
        }
        (e, t) => {
            return Err(format!(
                "parquet: unsupported value encoding {e} for physical type {t}"
            ))
        }
    }
    Ok(out)
}

fn value_to_string(v: &[u8], ptype: i64) -> String {
    match ptype {
        1 if v.len() == 4 => i32::from_le_bytes([v[0], v[1], v[2], v[3]]).to_string(),
        2 if v.len() == 8 => {
            let mut a = [0u8; 8];
            a.copy_from_slice(v);
            i64::from_le_bytes(a).to_string()
        }
        _ => String::from_utf8_lossy(v).into_owned(),
    }
}

// ---------------------------------------------------------------------------
// File metadata
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SchemaCol {
    name: String,
    ptype: Option<i64>,
    max_def: u16,
    nested: bool,
}

#[derive(Debug, Clone)]
struct ColumnChunkMeta {
    codec: i64,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    path: Vec<String>,
}

#[derive(Debug, Clone)]
struct RowGroupMeta {
    columns: Vec<ColumnChunkMeta>,
    num_rows: i64,
}

fn parse_schema(list: &[TValue]) -> Result<Vec<SchemaCol>, String> {
    // Flat schemas only: root + leaf children. Detect nesting via num_children.
    let mut cols = Vec::new();
    for (i, el) in list.iter().enumerate() {
        if i == 0 {
            continue;
        }
        let name = el.field(4).and_then(|v| v.as_str()).unwrap_or_default();
        let ptype = el.field(1).and_then(|v| v.as_i64());
        let rep = el.field(3).and_then(|v| v.as_i64()).unwrap_or(0);
        let children = el.field(5).and_then(|v| v.as_i64()).unwrap_or(0);
        let nested = children > 0 || rep == 2;
        let max_def = if rep == 1 { 1 } else { 0 };
        cols.push(SchemaCol { name, ptype, max_def, nested });
    }
    Ok(cols)
}

fn parse_row_groups(meta: &TValue) -> Result<Vec<RowGroupMeta>, String> {
    let mut out = Vec::new();
    let rgs = meta
        .field(4)
        .and_then(|v| v.as_list())
        .ok_or("parquet: missing row_groups")?;
    for rg in rgs {
        let mut columns = Vec::new();
        for cc in rg.field(1).and_then(|v| v.as_list()).unwrap_or(&[]) {
            let cmd = cc.field(3).ok_or("parquet: column chunk missing metadata")?;
            let path = cmd
                .field(3)
                .and_then(|v| v.as_list())
                .map(|l| l.iter().filter_map(|s| s.as_str()).collect())
                .unwrap_or_default();
            columns.push(ColumnChunkMeta {
                codec: cmd.field(4).and_then(|v| v.as_i64()).unwrap_or(0),
                data_page_offset: cmd.field(9).and_then(|v| v.as_i64()).unwrap_or(0),
                dictionary_page_offset: cmd.field(11).and_then(|v| v.as_i64()),
                path,
            });
            if cc.field(8).is_some() {
                return Err("parquet: encrypted column chunks are not supported".to_string());
            }
        }
        out.push(RowGroupMeta {
            columns,
            num_rows: rg.field(3).and_then(|v| v.as_i64()).unwrap_or(0),
        });
    }
    Ok(out)
}

/// Read one column chunk and return one entry per row (None for null).
fn read_column_chunk(
    file: &[u8],
    chunk: &ColumnChunkMeta,
    col: &SchemaCol,
    num_rows: usize,
) -> Result<Vec<Option<String>>, String> {
    let ptype = col.ptype.ok_or_else(|| format!("parquet: column '{}' has no physical type", col.name))?;
    if !matches!(ptype, 1 | 2 | 6) {
        return Err(format!(
            "parquet: column '{}' has unsupported physical type {ptype} (supported: BYTE_ARRAY, INT32, INT64)",
            col.name
        ));
    }
    let start = match chunk.dictionary_page_offset {
        Some(d) if d > 0 && d < chunk.data_page_offset => d,
        _ => chunk.data_page_offset,
    } as usize;
    let mut pos = start;
    let mut dictionary: Vec<Vec<u8>> = Vec::new();
    let mut rows: Vec<Option<String>> = Vec::with_capacity(num_rows);

    while rows.len() < num_rows {
        let header_bytes = file.get(pos..).ok_or("parquet: page offset past end of file")?;
        let (header, hlen) = parse_thrift_struct(header_bytes)?;
        pos += hlen;
        let ptype_page = header.field(1).and_then(|v| v.as_i64()).unwrap_or(-1);
        let uncompressed = header.field(2).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
        let compressed = header.field(3).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
        let body = file
            .get(pos..pos + compressed)
            .ok_or("parquet: truncated page body")?;
        pos += compressed;

        match ptype_page {
            2 => {
                // Dictionary page
                let dh = header.field(7).ok_or("parquet: dictionary page missing header")?;
                let n = dh.field(1).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
                let enc = dh.field(2).and_then(|v| v.as_i64()).unwrap_or(0);
                let data = decompress(chunk.codec, body, uncompressed)?;
                let enc = if enc == 2 { 0 } else { enc }; // PLAIN_DICTIONARY values are PLAIN
                dictionary = decode_plain_values(&data, enc, n, ptype)?;
            }
            0 => {
                // Data page v1
                let dh = header.field(5).ok_or("parquet: data page missing header")?;
                let num_values = dh.field(1).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
                let encoding = dh.field(2).and_then(|v| v.as_i64()).unwrap_or(0);
                let data = decompress(chunk.codec, body, uncompressed)?;
                let mut p = 0usize;
                let defs: Vec<u32> = if col.max_def > 0 {
                    let lb = data.get(0..4).ok_or("parquet: truncated definition levels")?;
                    let len = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                    p = 4;
                    let (d, used) = decode_rle_hybrid(
                        data.get(4..4 + len).ok_or("parquet: truncated definition level bytes")?,
                        bit_width(col.max_def as u32),
                        num_values,
                    )?;
                    let _ = used;
                    p += len;
                    d
                } else {
                    vec![0; num_values]
                };
                let non_null = if col.max_def > 0 {
                    defs.iter().filter(|&&d| d == col.max_def as u32).count()
                } else {
                    num_values
                };
                let values = decode_page_values(&data[p.min(data.len())..], encoding, non_null, ptype, &dictionary)?;
                append_rows(&mut rows, &defs, col, &values, ptype)?;
            }
            3 => {
                // Data page v2: levels are stored uncompressed before the (optionally compressed) values.
                let dh = header.field(8).ok_or("parquet: data page v2 missing header")?;
                let num_values = dh.field(1).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
                let encoding = dh.field(4).and_then(|v| v.as_i64()).unwrap_or(0);
                let def_len = dh.field(5).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
                let rep_len = dh.field(6).and_then(|v| v.as_i64()).unwrap_or(0) as usize;
                let is_compressed = !matches!(dh.field(7), Some(TValue::Bool(false)));
                let level_len = rep_len + def_len;
                let levels = body.get(..level_len).ok_or("parquet: truncated v2 levels")?;
                let defs: Vec<u32> = if col.max_def > 0 {
                    decode_rle_hybrid(&levels[rep_len..], bit_width(col.max_def as u32), num_values)?.0
                } else {
                    vec![0; num_values]
                };
                let value_bytes = &body[level_len..];
                let data = if is_compressed {
                    decompress(chunk.codec, value_bytes, uncompressed.saturating_sub(level_len))?
                } else {
                    value_bytes.to_vec()
                };
                let non_null = if col.max_def > 0 {
                    defs.iter().filter(|&&d| d == col.max_def as u32).count()
                } else {
                    num_values
                };
                let values = decode_page_values(&data, encoding, non_null, ptype, &dictionary)?;
                append_rows(&mut rows, &defs, col, &values, ptype)?;
            }
            1 => {} // index page: skip
            other => return Err(format!("parquet: unknown page type {other}")),
        }
    }
    rows.truncate(num_rows);
    Ok(rows)
}

fn decode_page_values(
    data: &[u8],
    encoding: i64,
    non_null: usize,
    ptype: i64,
    dictionary: &[Vec<u8>],
) -> Result<Vec<Vec<u8>>, String> {
    if encoding == 2 || encoding == 8 {
        // Dictionary indices: 1-byte bit width followed by RLE/bit-packed hybrid.
        if non_null == 0 {
            return Ok(Vec::new());
        }
        let bw = *data.first().ok_or("parquet: missing dictionary index bit width")?;
        let (idx, _) = decode_rle_hybrid(&data[1..], bw, non_null)?;
        let mut out = Vec::with_capacity(idx.len());
        for i in idx {
            out.push(
                dictionary
                    .get(i as usize)
                    .ok_or("parquet: dictionary index out of range")?
                    .clone(),
            );
        }
        if out.len() < non_null {
            return Err("parquet: dictionary index data ended early".to_string());
        }
        Ok(out)
    } else {
        decode_plain_values(data, encoding, non_null, ptype)
    }
}

fn append_rows(
    rows: &mut Vec<Option<String>>,
    defs: &[u32],
    col: &SchemaCol,
    values: &[Vec<u8>],
    ptype: i64,
) -> Result<(), String> {
    let mut vi = 0usize;
    for &d in defs {
        if col.max_def == 0 || d == col.max_def as u32 {
            let v = values.get(vi).ok_or("parquet: fewer values than definition levels")?;
            rows.push(Some(value_to_string(v, ptype)));
            vi += 1;
        } else {
            rows.push(None);
        }
    }
    Ok(())
}

/// One document read from a Parquet file.
#[derive(Debug, Clone)]
pub struct ParquetDoc {
    pub text: String,
    pub doc_id: Option<String>,
    pub row_index: usize,
}

/// Read the text column (and optional id column) from a Parquet file.
///
/// Mirrors `shardmill.readers._iter_parquet`: the text column falls back through
/// `text`, `content`, `document`, `body`; rows whose text is null are skipped;
/// missing ids default to `"<source>:<row>"` at the caller.
pub fn read_parquet_documents(
    path: &std::path::Path,
    text_field: &str,
    id_field: &str,
) -> Result<Vec<ParquetDoc>, String> {
    let file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.len() < 12 || &file[..4] != b"PAR1" || &file[file.len() - 4..] != b"PAR1" {
        return Err(format!("{}: not a Parquet file (missing PAR1 magic)", path.display()));
    }
    let flen = file.len();
    let meta_len = u32::from_le_bytes([file[flen - 8], file[flen - 7], file[flen - 6], file[flen - 5]]) as usize;
    if meta_len + 8 > flen {
        return Err("parquet: invalid footer length".to_string());
    }
    let meta_start = flen - 8 - meta_len;
    if file.get(meta_start.saturating_sub(4)..meta_start) == Some(b"PARE") {
        return Err("parquet: encrypted files are not supported".to_string());
    }
    let (meta, _) = parse_thrift_struct(&file[meta_start..flen - 8])?;
    let schema = parse_schema(
        meta.field(2)
            .and_then(|v| v.as_list())
            .ok_or("parquet: missing schema")?,
    )?;
    let row_groups = parse_row_groups(&meta)?;

    let find = |name: &str| schema.iter().position(|c| c.name == name);
    let text_idx = find(text_field)
        .or_else(|| ["text", "content", "document", "body"].iter().find_map(|f| find(f)))
        .ok_or_else(|| {
            let names: Vec<String> = schema.iter().map(|c| c.name.clone()).collect();
            format!(
                "{}: column '{}' not found (available: {:?})",
                path.display(),
                text_field,
                names
            )
        })?;
    if schema[text_idx].nested {
        return Err(format!("parquet: column '{}' is nested; only flat columns are supported", schema[text_idx].name));
    }
    let id_idx = find(id_field).filter(|&i| i != text_idx && !schema[i].nested);

    let mut docs = Vec::new();
    let mut row_index = 0usize;
    for rg in &row_groups {
        let n = rg.num_rows as usize;
        let locate = |col: &SchemaCol| {
            rg.columns.iter().find(|c| c.path.len() == 1 && c.path[0] == col.name)
        };
        let tchunk = locate(&schema[text_idx]).ok_or("parquet: text column chunk missing")?;
        let texts = read_column_chunk(&file, tchunk, &schema[text_idx], n)?;
        let ids = match id_idx {
            Some(i) => {
                let c = locate(&schema[i]).ok_or("parquet: id column chunk missing")?;
                Some(read_column_chunk(&file, c, &schema[i], n)?)
            }
            None => None,
        };
        for (i, t) in texts.into_iter().enumerate() {
            if let Some(text) = t {
                let doc_id = ids.as_ref().and_then(|v| v.get(i).cloned().flatten());
                docs.push(ParquetDoc { text, doc_id, row_index });
            }
            row_index += 1;
        }
    }
    Ok(docs)
}


/// Command-line helper: print Parquet documents as JSONL records.
pub fn dump_cli(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("usage: parquet-dump <file> [text_field] [id_field]")?;
    let text_field = args.get(1).map(|s| s.as_str()).unwrap_or("text");
    let id_field = args.get(2).map(|s| s.as_str()).unwrap_or("id");
    let docs = read_parquet_documents(std::path::Path::new(path), text_field, id_field)?;
    let mut out = String::new();
    for d in &docs {
        out.push_str(&format!(
            "{{\"row\": {}, \"id\": {}, \"text\": {}}}\n",
            d.row_index,
            match &d.doc_id {
                Some(i) => crate::json::escape_json_str(i),
                None => "null".to_string(),
            },
            crate::json::escape_json_str(&d.text)
        ));
    }
    print!("{out}");
    Ok(())
}
