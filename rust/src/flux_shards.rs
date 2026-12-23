// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Bit-exact FLUX 2.1.0 binary shard writer & reader in Rust.
//!
//! Wire-compatible with \`shardmill/flux_shards.py\`: shards written by Python can be
//! verified and read by Rust, and shards written by Rust can be verified and read by Python.

use crate::dedup::sha256;
use crate::json::{escape_json_str, parse_json};
use crate::packing::PackedBlock;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const SHARD_DICTIONARY: &[&str] = &[
    "format",
    "shardmill.flux.v1",
    "shard_index",
    "seq_len",
    "compressed",
    "blocks",
    "block_id",
    "real_tokens",
    "tokens_b",
    "doc_ids_b",
    "cu_seqlens_b",
    "loss_mask_b",
    "boundaries_b",
];

const MAGIC_V3: &[u8; 4] = b"FLX3";
const FLAG_DICTIONARY: u8 = 0x01;
const FLAG_SIGNED: u8 = 0x04;

const TAG_NULL: u8 = 0x00;
const TAG_FALSE: u8 = 0x01;
const TAG_TRUE: u8 = 0x02;
const TAG_INT: u8 = 0x03;
const TAG_FLOAT: u8 = 0x04;
const TAG_STRING: u8 = 0x05;
const TAG_BYTES: u8 = 0x06;
const TAG_LIST: u8 = 0x07;
const TAG_DICT: u8 = 0x08;
const TAG_STRING_REF: u8 = 0x09;

#[derive(Debug, Clone, PartialEq)]
pub struct ShardEntry {
    pub shard_index: usize,
    pub filename: String,
    pub blocks_count: usize,
    pub real_tokens: usize,
    pub total_capacity: usize,
    pub byte_size: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShardManifest {
    pub version: String,
    pub flux_version: String,
    pub seq_len: usize,
    pub compressed: bool,
    pub signed: bool,
    pub total_shards: usize,
    pub total_blocks: usize,
    pub total_real_tokens: usize,
    pub total_bytes: usize,
    pub shards: Vec<ShardEntry>,
}

fn put_varint(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push(((n & 0x7F) as u8) | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err("truncated varint".to_string());
        }
        let b = buf[*pos];
        *pos += 1;
        if shift >= 64 {
            return Err("varint overflow".to_string());
        }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256(key);
        k[..32].copy_from_slice(&kh);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(msg);
    let inner_hash = sha256(&inner);

    let mut outer = Vec::with_capacity(96);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn shard_dictionary_id() -> [u8; 4] {
    let mut canon = Vec::new();
    canon.extend_from_slice(b"FLUXDICT");
    put_varint(&mut canon, SHARD_DICTIONARY.len() as u64);
    for &s in SHARD_DICTIONARY {
        let b = s.as_bytes();
        put_varint(&mut canon, b.len() as u64);
        canon.extend_from_slice(b);
    }
    let digest = sha256(&canon);
    [digest[0], digest[1], digest[2], digest[3]]
}

#[derive(Debug, Clone)]
enum FluxVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<FluxVal>),
    Dict(Vec<(String, FluxVal)>),
}

struct FluxEncoder {
    out: Vec<u8>,
    base: HashMap<String, usize>,
    strings: HashMap<String, usize>,
}

impl FluxEncoder {
    fn new(dict: &[&str]) -> Self {
        let mut base = HashMap::with_capacity(dict.len());
        for (i, &s) in dict.iter().enumerate() {
            base.insert(s.to_string(), i);
        }
        Self {
            out: Vec::new(),
            base,
            strings: HashMap::new(),
        }
    }

    fn write_string(&mut self, s: &str) {
        if let Some(&idx) = self.strings.get(s).or_else(|| self.base.get(s)) {
            self.out.push(TAG_STRING_REF);
            put_varint(&mut self.out, idx as u64);
            return;
        }
        let next_idx = self.base.len() + self.strings.len();
        self.strings.insert(s.to_string(), next_idx);
        let raw = s.as_bytes();
        self.out.push(TAG_STRING);
        put_varint(&mut self.out, raw.len() as u64);
        self.out.extend_from_slice(raw);
    }

    fn write_val(&mut self, val: &FluxVal) {
        match val {
            FluxVal::Null => self.out.push(TAG_NULL),
            FluxVal::Bool(false) => self.out.push(TAG_FALSE),
            FluxVal::Bool(true) => self.out.push(TAG_TRUE),
            FluxVal::Int(v) => {
                self.out.push(TAG_INT);
                let zz = ((*v << 1) ^ (*v >> 63)) as u64;
                put_varint(&mut self.out, zz);
            }
            FluxVal::Float(f) => {
                self.out.push(TAG_FLOAT);
                self.out.extend_from_slice(&f.to_le_bytes());
            }
            FluxVal::Str(s) => self.write_string(s),
            FluxVal::Bytes(b) => {
                self.out.push(TAG_BYTES);
                put_varint(&mut self.out, b.len() as u64);
                self.out.extend_from_slice(b);
            }
            FluxVal::List(items) => {
                self.out.push(TAG_LIST);
                put_varint(&mut self.out, items.len() as u64);
                for it in items {
                    self.write_val(it);
                }
            }
            FluxVal::Dict(entries) => {
                self.out.push(TAG_DICT);
                put_varint(&mut self.out, entries.len() as u64);
                for (k, v) in entries {
                    self.write_string(k);
                    self.write_val(v);
                }
            }
        }
    }
}

struct FluxDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
    base: Vec<String>,
    strings: Vec<String>,
}

impl<'a> FluxDecoder<'a> {
    fn new(buf: &'a [u8], dict: &[&str]) -> Self {
        Self {
            buf,
            pos: 0,
            base: dict.iter().map(|s| (*s).to_string()).collect(),
            strings: Vec::new(),
        }
    }

    fn read_str_tag(&mut self) -> Result<String, String> {
        if self.pos >= self.buf.len() {
            return Err("truncated string tag".to_string());
        }
        let tag = self.buf[self.pos];
        self.pos += 1;
        match tag {
            TAG_STRING => {
                let len = read_varint(self.buf, &mut self.pos)? as usize;
                if self.pos + len > self.buf.len() {
                    return Err("truncated string bytes".to_string());
                }
                let s = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
                    .map_err(|_| "invalid utf-8 string".to_string())?
                    .to_string();
                self.pos += len;
                self.strings.push(s.clone());
                Ok(s)
            }
            TAG_STRING_REF => {
                let idx = read_varint(self.buf, &mut self.pos)? as usize;
                if idx < self.base.len() {
                    Ok(self.base[idx].clone())
                } else if idx - self.base.len() < self.strings.len() {
                    Ok(self.strings[idx - self.base.len()].clone())
                } else {
                    Err(format!("invalid string ref {idx}"))
                }
            }
            _ => Err(format!("expected string tag, got 0x{tag:02x}")),
        }
    }

    fn read_val(&mut self) -> Result<FluxVal, String> {
        if self.pos >= self.buf.len() {
            return Err("truncated value".to_string());
        }
        let tag = self.buf[self.pos];
        self.pos += 1;
        match tag {
            TAG_NULL => Ok(FluxVal::Null),
            TAG_FALSE => Ok(FluxVal::Bool(false)),
            TAG_TRUE => Ok(FluxVal::Bool(true)),
            TAG_INT => {
                let zz = read_varint(self.buf, &mut self.pos)?;
                let v = ((zz >> 1) as i64) ^ (-((zz & 1) as i64));
                Ok(FluxVal::Int(v))
            }
            TAG_FLOAT => {
                if self.pos + 8 > self.buf.len() {
                    return Err("truncated float".to_string());
                }
                let arr: [u8; 8] = self.buf[self.pos..self.pos + 8].try_into().unwrap();
                self.pos += 8;
                Ok(FluxVal::Float(f64::from_le_bytes(arr)))
            }
            TAG_STRING => {
                self.pos -= 1;
                Ok(FluxVal::Str(self.read_str_tag()?))
            }
            TAG_STRING_REF => {
                self.pos -= 1;
                Ok(FluxVal::Str(self.read_str_tag()?))
            }
            TAG_BYTES => {
                let len = read_varint(self.buf, &mut self.pos)? as usize;
                if self.pos + len > self.buf.len() {
                    return Err("truncated bytes".to_string());
                }
                let b = self.buf[self.pos..self.pos + len].to_vec();
                self.pos += len;
                Ok(FluxVal::Bytes(b))
            }
            TAG_LIST => {
                let count = read_varint(self.buf, &mut self.pos)? as usize;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_val()?);
                }
                Ok(FluxVal::List(items))
            }
            TAG_DICT => {
                let count = read_varint(self.buf, &mut self.pos)? as usize;
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    let k = self.read_str_tag()?;
                    let v = self.read_val()?;
                    entries.push((k, v));
                }
                Ok(FluxVal::Dict(entries))
            }
            _ => Err(format!("unknown FLUX tag 0x{tag:02x}")),
        }
    }
}

fn encode_frame(val: &FluxVal, hmac_key: Option<&[u8]>) -> Vec<u8> {
    let mut enc = FluxEncoder::new(SHARD_DICTIONARY);
    enc.write_val(val);
    let payload = enc.out;

    let dict_id = shard_dictionary_id();
    let flags = FLAG_DICTIONARY | if hmac_key.is_some() { FLAG_SIGNED } else { 0 };

    let mut out = Vec::with_capacity(16 + payload.len() + 36);
    out.extend_from_slice(MAGIC_V3);
    out.push(0u8); // message_type = GENERIC
    out.push(flags);
    out.extend_from_slice(&dict_id);
    put_varint(&mut out, payload.len() as u64);
    out.extend_from_slice(&payload);
    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    if let Some(key) = hmac_key {
        let tag = hmac_sha256(key, &out);
        out.extend_from_slice(&tag);
    }
    out
}

fn decode_frame(frame: &[u8], hmac_key: Option<&[u8]>) -> Result<FluxVal, String> {
    if frame.len() < 14 || &frame[0..4] != MAGIC_V3 {
        return Err("bad FLX3 magic or truncated frame".to_string());
    }
    let flags = frame[5];
    let has_dict = (flags & FLAG_DICTIONARY) != 0;
    let is_signed = (flags & FLAG_SIGNED) != 0;

    let body_end = if is_signed {
        let key = hmac_key.ok_or_else(|| "frame is HMAC-signed; hmac_key required".to_string())?;
        if frame.len() < 46 {
            return Err("truncated signed frame".to_string());
        }
        let split = frame.len() - 32;
        let expected = hmac_sha256(key, &frame[..split]);
        let mut diff = 0u8;
        for (a, b) in expected.iter().zip(&frame[split..]) {
            diff |= a ^ b;
        }
        if diff != 0 {
            return Err("HMAC-SHA256 signature verification failed".to_string());
        }
        split
    } else {
        frame.len()
    };

    if body_end < 10 {
        return Err("truncated frame before CRC".to_string());
    }
    let crc_offset = body_end - 4;
    let stored_crc = u32::from_le_bytes(frame[crc_offset..body_end].try_into().unwrap());
    let actual_crc = crc32_ieee(&frame[..crc_offset]);
    if stored_crc != actual_crc {
        return Err("CRC-32 mismatch".to_string());
    }

    let mut pos = 6usize;
    if has_dict {
        if pos + 4 > crc_offset {
            return Err("truncated dictionary id".to_string());
        }
        let expected_id = shard_dictionary_id();
        if frame[pos..pos + 4] != expected_id {
            return Err("dictionary id mismatch".to_string());
        }
        pos += 4;
    }
    let payload_len = read_varint(&frame[..crc_offset], &mut pos)? as usize;
    if pos + payload_len != crc_offset {
        return Err("payload length does not match frame size".to_string());
    }
    let mut dec = FluxDecoder::new(&frame[pos..pos + payload_len], SHARD_DICTIONARY);
    dec.read_val()
}

fn pack_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_u32s(raw: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    let mut i = 0;
    while i + 4 <= raw.len() {
        out.push(u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]));
        i += 4;
    }
    out
}

fn pack_i32s(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&(v as i32).to_le_bytes());
    }
    out
}

fn unpack_i32s(raw: &[u8]) -> Vec<i64> {
    let mut out = Vec::with_capacity(raw.len() / 4);
    let mut i = 0;
    while i + 4 <= raw.len() {
        out.push(i32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]) as i64);
        i += 4;
    }
    out
}

fn pack_bits(bits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn unpack_bits(raw: &[u8], n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            if (raw[i >> 3] & (1u8 << (i & 7))) != 0 {
                1
            } else {
                0
            }
        })
        .collect()
}

fn zlib_compress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).map_err(|e| e.to_string())?;
    enc.finish().map_err(|e| e.to_string())
}

fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = ZlibDecoder::new(data);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn encode_block(block: &PackedBlock, compress: bool) -> Result<FluxVal, String> {
    let mut tok_b = pack_u32s(&block.tokens);
    let mut doc_b = pack_i32s(&block.doc_ids);
    let cu_u32: Vec<u32> = block.cu_seqlens.iter().map(|&x| x as u32).collect();
    let cu_b = pack_u32s(&cu_u32);
    let mut mask_b = pack_bits(&block.loss_mask);
    let mut flat_bounds = Vec::with_capacity(block.attention_boundaries.len() * 2);
    for &(s, e) in &block.attention_boundaries {
        flat_bounds.push(s as u32);
        flat_bounds.push(e as u32);
    }
    let bound_b = pack_u32s(&flat_bounds);

    if compress {
        tok_b = zlib_compress(&tok_b)?;
        doc_b = zlib_compress(&doc_b)?;
        mask_b = zlib_compress(&mask_b)?;
    }

    Ok(FluxVal::Dict(vec![
        ("block_id".to_string(), FluxVal::Int(block.block_id as i64)),
        ("seq_len".to_string(), FluxVal::Int(block.seq_len as i64)),
        ("real_tokens".to_string(), FluxVal::Int(block.real_tokens as i64)),
        ("tokens_b".to_string(), FluxVal::Bytes(tok_b)),
        ("doc_ids_b".to_string(), FluxVal::Bytes(doc_b)),
        ("cu_seqlens_b".to_string(), FluxVal::Bytes(cu_b)),
        ("loss_mask_b".to_string(), FluxVal::Bytes(mask_b)),
        ("boundaries_b".to_string(), FluxVal::Bytes(bound_b)),
    ]))
}

fn get_field<'a>(entries: &'a [(String, FluxVal)], name: &str) -> Result<&'a FluxVal, String> {
    entries
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v)
        .ok_or_else(|| format!("missing field '{name}'"))
}

fn as_int(v: &FluxVal) -> Result<i64, String> {
    match v {
        FluxVal::Int(n) => Ok(*n),
        _ => Err("expected int".to_string()),
    }
}

fn as_bytes(v: &FluxVal) -> Result<&[u8], String> {
    match v {
        FluxVal::Bytes(b) => Ok(b.as_slice()),
        _ => Err("expected bytes".to_string()),
    }
}

fn decode_block(val: &FluxVal, compressed: bool) -> Result<PackedBlock, String> {
    let FluxVal::Dict(entries) = val else {
        return Err("block must be a dict".to_string());
    };
    let block_id = as_int(get_field(entries, "block_id")?)? as usize;
    let seq_len = as_int(get_field(entries, "seq_len")?)? as usize;
    let real_tokens = as_int(get_field(entries, "real_tokens")?)? as usize;

    let tok_raw = as_bytes(get_field(entries, "tokens_b")?)?;
    let doc_raw = as_bytes(get_field(entries, "doc_ids_b")?)?;
    let cu_raw = as_bytes(get_field(entries, "cu_seqlens_b")?)?;
    let mask_raw = as_bytes(get_field(entries, "loss_mask_b")?)?;
    let bound_raw = as_bytes(get_field(entries, "boundaries_b")?)?;

    let tok_b = if compressed { zlib_decompress(tok_raw)? } else { tok_raw.to_vec() };
    let doc_b = if compressed { zlib_decompress(doc_raw)? } else { doc_raw.to_vec() };
    let mask_b = if compressed { zlib_decompress(mask_raw)? } else { mask_raw.to_vec() };

    let cu_seqlens: Vec<usize> = unpack_u32s(cu_raw).into_iter().map(|x| x as usize).collect();
    let flat_b = unpack_u32s(bound_raw);
    let mut bounds = Vec::with_capacity(flat_b.len() / 2);
    let mut bi = 0;
    while bi + 1 < flat_b.len() {
        bounds.push((flat_b[bi] as usize, flat_b[bi + 1] as usize));
        bi += 2;
    }

    Ok(PackedBlock {
        block_id,
        seq_len,
        tokens: unpack_u32s(&tok_b),
        doc_ids: unpack_i32s(&doc_b),
        cu_seqlens,
        loss_mask: unpack_bits(&mask_b, seq_len),
        attention_boundaries: bounds,
        real_tokens,
    })
}

/// Write packed blocks into integrity-checked FLUX 2.1.0 binary shards + manifest.json.
pub fn write_flux_shards<P: AsRef<Path>>(
    blocks: &[PackedBlock],
    output_dir: P,
    blocks_per_shard: usize,
    compress: bool,
    hmac_key: Option<&[u8]>,
) -> Result<ShardManifest, String> {
    if blocks_per_shard == 0 {
        return Err("blocks_per_shard must be > 0".to_string());
    }
    let out_path = output_dir.as_ref();
    fs::create_dir_all(out_path).map_err(|e| e.to_string())?;

    let seq_len = blocks.first().map(|b| b.seq_len).unwrap_or(0);
    let mut entries = Vec::new();
    let mut total_bytes = 0usize;
    let mut total_real_tokens = 0usize;

    for (shard_idx, chunk) in blocks.chunks(blocks_per_shard).enumerate() {
        let mut enc_blocks = Vec::with_capacity(chunk.len());
        for b in chunk {
            enc_blocks.push(encode_block(b, compress)?);
        }
        let payload = FluxVal::Dict(vec![
            ("format".to_string(), FluxVal::Str("shardmill.flux.v1".to_string())),
            ("shard_index".to_string(), FluxVal::Int(shard_idx as i64)),
            ("seq_len".to_string(), FluxVal::Int(seq_len as i64)),
            ("compressed".to_string(), FluxVal::Bool(compress)),
            ("blocks".to_string(), FluxVal::List(enc_blocks)),
        ]);
        let frame = encode_frame(&payload, hmac_key);
        let fname = format!("shard-{shard_idx:05}.flx");
        fs::write(out_path.join(&fname), &frame).map_err(|e| e.to_string())?;
        let digest = hex_lower(&sha256(&frame));
        let real_toks: usize = chunk.iter().map(|b| b.real_tokens).sum();
        let cap: usize = chunk.iter().map(|b| b.seq_len).sum();
        total_bytes += frame.len();
        total_real_tokens += real_toks;
        entries.push(ShardEntry {
            shard_index: shard_idx,
            filename: fname,
            blocks_count: chunk.len(),
            real_tokens: real_toks,
            total_capacity: cap,
            byte_size: frame.len(),
            sha256: digest,
        });
    }

    let manifest = ShardManifest {
        version: "1.0".to_string(),
        flux_version: "2.1.0".to_string(),
        seq_len,
        compressed: compress,
        signed: hmac_key.is_some(),
        total_shards: entries.len(),
        total_blocks: blocks.len(),
        total_real_tokens,
        total_bytes,
        shards: entries,
    };

    // Serialize manifest.json matching Python ShardManifest.to_dict()
    let mut shards_json = Vec::with_capacity(manifest.shards.len());
    for s in &manifest.shards {
        shards_json.push(format!(
            "    {{\n      \"blocks_count\": {},\n      \"byte_size\": {},\n      \"filename\": {},\n      \"real_tokens\": {},\n      \"sha256\": {},\n      \"shard_index\": {},\n      \"total_capacity\": {}\n    }}",
            s.blocks_count,
            s.byte_size,
            escape_json_str(&s.filename),
            s.real_tokens,
            escape_json_str(&s.sha256),
            s.shard_index,
            s.total_capacity
        ));
    }
    let manifest_json = format!(
        "{{\n  \"compressed\": {},\n  \"flux_version\": {},\n  \"seq_len\": {},\n  \"shards\": [\n{}\n  ],\n  \"signed\": {},\n  \"total_blocks\": {},\n  \"total_bytes\": {},\n  \"total_real_tokens\": {},\n  \"total_shards\": {},\n  \"version\": {}\n}}\n",
        manifest.compressed,
        escape_json_str(&manifest.flux_version),
        manifest.seq_len,
        shards_json.join(",\n"),
        manifest.signed,
        manifest.total_blocks,
        manifest.total_bytes,
        manifest.total_real_tokens,
        manifest.total_shards,
        escape_json_str(&manifest.version)
    );
    fs::write(out_path.join("manifest.json"), manifest_json).map_err(|e| e.to_string())?;
    Ok(manifest)
}

/// Verified reader for FLUX 2.1.0 shard directories (reads shards written by Python or Rust).
pub struct ShardReader {
    shard_dir: PathBuf,
    hmac_key: Option<Vec<u8>>,
    verify_sha256: bool,
    pub manifest: ShardManifest,
}

impl ShardReader {
    pub fn open<P: AsRef<Path>>(
        shard_dir: P,
        hmac_key: Option<&[u8]>,
        verify_sha256: bool,
    ) -> Result<Self, String> {
        let dir = shard_dir.as_ref().to_path_buf();
        let mtext = fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("missing manifest.json: {e}"))?;
        let val = parse_json(&mtext)?;
        let obj = val
            .as_object()
            .ok_or_else(|| "manifest.json must be a JSON object".to_string())?;

        let mut shards = Vec::new();
        if let Some(arr) = obj.get("shards").and_then(|v| v.as_array()) {
            for item in arr {
                let s = item
                    .as_object()
                    .ok_or_else(|| "shard entry must be an object".to_string())?;
                shards.push(ShardEntry {
                    shard_index: s.get("shard_index").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    filename: s.get("filename").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    blocks_count: s.get("blocks_count").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    real_tokens: s.get("real_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    total_capacity: s.get("total_capacity").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    byte_size: s.get("byte_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    sha256: s.get("sha256").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                });
            }
        }

        let signed = obj.get("signed").and_then(|v| v.as_bool()).unwrap_or(false);
        if signed && hmac_key.is_none() {
            return Err("Shards are HMAC-signed; hmac_key is required to read".to_string());
        }

        let manifest = ShardManifest {
            version: obj.get("version").and_then(|v| v.as_str()).unwrap_or("1.0").to_string(),
            flux_version: obj.get("flux_version").and_then(|v| v.as_str()).unwrap_or("2.1.0").to_string(),
            seq_len: obj.get("seq_len").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            compressed: obj.get("compressed").and_then(|v| v.as_bool()).unwrap_or(true),
            signed,
            total_shards: obj.get("total_shards").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            total_blocks: obj.get("total_blocks").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            total_real_tokens: obj.get("total_real_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            total_bytes: obj.get("total_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            shards,
        };

        Ok(Self {
            shard_dir: dir,
            hmac_key: hmac_key.map(|k| k.to_vec()),
            verify_sha256,
            manifest,
        })
    }

    pub fn read_shard(&self, shard_index: usize) -> Result<Vec<PackedBlock>, String> {
        let entry = self
            .manifest
            .shards
            .get(shard_index)
            .ok_or_else(|| format!("shard_index {shard_index} out of range"))?;
        let raw = fs::read(self.shard_dir.join(&entry.filename)).map_err(|e| e.to_string())?;
        if self.verify_sha256 {
            let actual = hex_lower(&sha256(&raw));
            if actual != entry.sha256 {
                return Err(format!("SHA-256 mismatch on {}", entry.filename));
            }
        }
        let val = decode_frame(&raw, self.hmac_key.as_deref())?;
        let FluxVal::Dict(entries) = val else {
            return Err("shard payload must be a dict".to_string());
        };
        let compressed = match get_field(&entries, "compressed")? {
            FluxVal::Bool(b) => *b,
            _ => self.manifest.compressed,
        };
        let FluxVal::List(raw_blocks) = get_field(&entries, "blocks")? else {
            return Err("shard blocks must be a list".to_string());
        };
        let mut out = Vec::with_capacity(raw_blocks.len());
        for rb in raw_blocks {
            out.push(decode_block(rb, compressed)?);
        }
        Ok(out)
    }

    pub fn read_all_blocks(&self) -> Result<Vec<PackedBlock>, String> {
        let mut all = Vec::with_capacity(self.manifest.total_blocks);
        for i in 0..self.manifest.shards.len() {
            all.extend(self.read_shard(i)?);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::{pack_sequences, PackOptions};

    #[test]
    fn test_flux_shard_write_read_compressed_and_signed() {
        let seqs = vec![vec![10u32; 12], vec![20; 8], vec![30; 12], vec![40; 16]];
        let res = pack_sequences(
            &seqs,
            &PackOptions {
                seq_len: 32,
                ..Default::default()
            },
        )
        .unwrap();

        let tmp = std::env::temp_dir().join("shardmill_rust_flux_test");
        let _ = fs::remove_dir_all(&tmp);
        let key = b"test-hmac-key-for-flux";
        let manifest = write_flux_shards(&res.blocks, &tmp, 1, true, Some(key)).unwrap();
        assert_eq!(manifest.total_blocks, res.blocks.len());
        assert!(manifest.signed);

        let reader = ShardReader::open(&tmp, Some(key), true).unwrap();
        let loaded = reader.read_all_blocks().unwrap();
        assert_eq!(loaded, res.blocks);

        // Wrong key must fail
        let bad = ShardReader::open(&tmp, Some(b"wrong-key"), true).unwrap();
        assert!(bad.read_shard(0).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
