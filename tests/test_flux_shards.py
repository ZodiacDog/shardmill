# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""FLUX 2.1.0 shards: write/read round-trips (compressed/uncompressed, signed/unsigned), manifest
verification, SHA-256 / CRC-32 / HMAC-SHA256 tamper detection, resumable iteration, size vs JSONL."""

from __future__ import annotations

import hashlib
import hmac
import json
import random
import zlib
from pathlib import Path

import pytest

from shardmill._vendor import flux_protocol
from shardmill._vendor.flux_protocol import decode
from shardmill.flux_shards import (
    ShardIntegrityError,
    ShardManifest,
    ShardReader,
    write_flux_shards,
)
from shardmill.packing import PackedBlock, pack_sequences, simple_tokenize

KEY = b"shardmill-test-hmac-key"


def make_blocks(n_docs: int = 120, seq_len: int = 64, seed: int = 2) -> list[PackedBlock]:
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "shard", "pack", "flux"]
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(4, 90))) for _ in range(n_docs)]
    res = pack_sequences([simple_tokenize(d) for d in docs], seq_len=seq_len)
    assert len(res.blocks) >= 4
    return res.blocks


def read_all(directory: Path, key: bytes | None = None) -> list[PackedBlock]:
    reader = ShardReader(directory, hmac_key=key)
    return [blk for _, _, blk in reader.iter_blocks()]


def shard_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("shard-*.flx"))


def rewrite_manifest_sha(directory: Path, shard_index: int) -> None:
    """Recompute the manifest SHA-256 for a shard so the inner FLUX checks are exercised."""
    mpath = directory / "manifest.json"
    data = json.loads(mpath.read_text(encoding="utf-8"))
    entry = data["shards"][shard_index]
    raw = (directory / entry["filename"]).read_bytes()
    entry["sha256"] = hashlib.sha256(raw).hexdigest()
    entry["byte_size"] = len(raw)
    mpath.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_vendored_flux_is_2_1_0() -> None:
    assert flux_protocol.__version__ == "2.1.0"


@pytest.mark.parametrize("compress", [True, False])
@pytest.mark.parametrize("signed", [True, False])
def test_round_trip_all_modes(tmp_path: Path, compress: bool, signed: bool) -> None:
    blocks = make_blocks()
    manifest = write_flux_shards(
        blocks, tmp_path, blocks_per_shard=3, compress=compress, hmac_key=KEY if signed else None
    )
    assert manifest.compressed is compress
    assert manifest.signed is signed
    assert manifest.flux_version == "2.1.0"
    got = read_all(tmp_path, KEY if signed else None)
    assert got == blocks
    reader = ShardReader(tmp_path, hmac_key=KEY if signed else None)
    assert reader.verify_all() == (True, len(blocks))


def test_empty_blocks_writes_manifest_only(tmp_path: Path) -> None:
    manifest = write_flux_shards([], tmp_path)
    assert manifest.total_shards == 0
    assert manifest.total_blocks == 0
    assert (tmp_path / "manifest.json").is_file()
    assert read_all(tmp_path) == []


def test_blocks_per_shard_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_flux_shards(make_blocks(20), tmp_path, blocks_per_shard=0)


def test_frame_magic_and_dictionary(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, blocks_per_shard=4)
    for f in shard_files(tmp_path):
        raw = f.read_bytes()
        assert raw[:4] in (b"FLX2", b"FLX3")
        payload = decode(raw, dictionary=__import__("shardmill.flux_shards", fromlist=["x"]).SHARD_DICTIONARY)
        assert payload["format"] == "shardmill.flux.v1"


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_fields_and_round_trip(tmp_path: Path) -> None:
    blocks = make_blocks()
    manifest = write_flux_shards(blocks, tmp_path, blocks_per_shard=5)
    on_disk = ShardManifest.from_dict(json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")))
    assert on_disk == manifest
    assert ShardManifest.from_dict(manifest.to_dict()) == manifest

    files = shard_files(tmp_path)
    assert manifest.total_shards == len(files) == -(-len(blocks) // 5)
    assert manifest.total_blocks == len(blocks)
    assert manifest.seq_len == blocks[0].seq_len
    assert manifest.total_real_tokens == sum(b.real_tokens for b in blocks)
    assert manifest.total_bytes == sum(f.stat().st_size for f in files)
    assert sum(s.blocks_count for s in manifest.shards) == len(blocks)
    for i, (entry, f) in enumerate(zip(manifest.shards, files, strict=True)):
        raw = f.read_bytes()
        assert entry.shard_index == i
        assert entry.filename == f"shard-{i:05d}.flx" == f.name
        assert entry.byte_size == len(raw)
        assert entry.sha256 == hashlib.sha256(raw).hexdigest()
        assert entry.total_capacity == entry.blocks_count * manifest.seq_len
        assert entry.blocks_count <= 5


def test_writes_are_deterministic(tmp_path: Path) -> None:
    blocks = make_blocks()
    a, b = tmp_path / "a", tmp_path / "b"
    ma = write_flux_shards(blocks, a, blocks_per_shard=4)
    mb = write_flux_shards(blocks, b, blocks_per_shard=4)
    assert ma == mb
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    for fa, fb in zip(shard_files(a), shard_files(b), strict=True):
        assert fa.read_bytes() == fb.read_bytes()


# ---------------------------------------------------------------------------
# Integrity / tamper detection
# ---------------------------------------------------------------------------


def _tamper(path: Path, offset: int) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset] ^= 0x01
    path.write_bytes(bytes(raw))


def test_sha256_detects_tamper(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(), tmp_path, blocks_per_shard=3)
    _tamper(shard_files(tmp_path)[1], 10)
    reader = ShardReader(tmp_path)
    reader.read_shard(0)
    with pytest.raises(ShardIntegrityError, match="SHA-256"):
        reader.read_shard(1)
    with pytest.raises(ShardIntegrityError):
        reader.verify_all()


def test_crc32_detects_tamper_when_manifest_sha_rewritten(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(), tmp_path, blocks_per_shard=3, compress=False)
    _tamper(shard_files(tmp_path)[0], 12)
    rewrite_manifest_sha(tmp_path, 0)
    with pytest.raises(ShardIntegrityError, match="FLUX"):
        ShardReader(tmp_path).read_shard(0)


def test_crc32_value_in_frame_matches_zlib(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, blocks_per_shard=100)
    raw = shard_files(tmp_path)[0].read_bytes()
    stored = int.from_bytes(raw[-4:], "little")
    assert stored == zlib.crc32(raw[:-4])


def test_hmac_detects_tamper_with_correct_crc_and_sha(tmp_path: Path) -> None:
    """Flip a payload byte, then fix the CRC and manifest SHA so only the HMAC can catch it."""
    write_flux_shards(make_blocks(), tmp_path, blocks_per_shard=3, hmac_key=KEY)
    f = shard_files(tmp_path)[0]
    raw = bytearray(f.read_bytes())
    assert raw[:4] == b"FLX3"
    body_end = len(raw) - 32 - 4  # [.. body][crc 4][hmac 32]
    raw[body_end - 3] ^= 0x01
    raw[body_end : body_end + 4] = zlib.crc32(bytes(raw[:body_end])).to_bytes(4, "little")
    f.write_bytes(bytes(raw))
    rewrite_manifest_sha(tmp_path, 0)
    with pytest.raises(ShardIntegrityError, match="FLUX"):
        ShardReader(tmp_path, hmac_key=KEY).read_shard(0)


def test_hmac_tag_covers_frame(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, blocks_per_shard=100, hmac_key=KEY)
    raw = shard_files(tmp_path)[0].read_bytes()
    assert hmac.compare_digest(hmac.new(KEY, raw[:-32], hashlib.sha256).digest(), raw[-32:])


def test_wrong_hmac_key_rejected(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, hmac_key=KEY)
    with pytest.raises(ShardIntegrityError):
        ShardReader(tmp_path, hmac_key=b"wrong-key").read_shard(0)


def test_signed_shards_require_key(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, hmac_key=KEY)
    with pytest.raises(ShardIntegrityError, match="hmac_key"):
        ShardReader(tmp_path)


def test_truncated_shard_detected(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path)
    f = shard_files(tmp_path)[0]
    f.write_bytes(f.read_bytes()[:-6])
    with pytest.raises(ShardIntegrityError):
        ShardReader(tmp_path).read_shard(0)
    rewrite_manifest_sha(tmp_path, 0)
    with pytest.raises(ShardIntegrityError):
        ShardReader(tmp_path).read_shard(0)


def test_missing_manifest_or_shard(tmp_path: Path) -> None:
    with pytest.raises(ShardIntegrityError, match="manifest"):
        ShardReader(tmp_path)
    write_flux_shards(make_blocks(30), tmp_path)
    shard_files(tmp_path)[0].unlink()
    with pytest.raises(ShardIntegrityError, match="Missing shard"):
        ShardReader(tmp_path).read_shard(0)


def test_shard_index_out_of_range(tmp_path: Path) -> None:
    m = write_flux_shards(make_blocks(30), tmp_path, blocks_per_shard=100)
    reader = ShardReader(tmp_path)
    with pytest.raises(IndexError):
        reader.read_shard(m.total_shards)
    with pytest.raises(IndexError):
        reader.read_shard(-1)


def test_verify_sha_can_be_disabled_but_crc_still_checks(tmp_path: Path) -> None:
    write_flux_shards(make_blocks(30), tmp_path, compress=False)
    f = shard_files(tmp_path)[0]
    _tamper(f, 14)
    with pytest.raises(ShardIntegrityError):
        ShardReader(tmp_path, verify_sha256=False).read_shard(0)


# ---------------------------------------------------------------------------
# Resumable streaming
# ---------------------------------------------------------------------------


def test_iter_blocks_yields_positions(tmp_path: Path) -> None:
    blocks = make_blocks()
    m = write_flux_shards(blocks, tmp_path, blocks_per_shard=3)
    positions = [(s, b) for s, b, _ in ShardReader(tmp_path).iter_blocks()]
    expected = []
    for s, entry in enumerate(m.shards):
        expected += [(s, b) for b in range(entry.blocks_count)]
    assert positions == expected


@pytest.mark.parametrize(("start_shard", "start_block"), [(0, 0), (0, 2), (1, 0), (2, 1), (3, 2)])
def test_resume_from_cursor_matches_suffix(tmp_path: Path, start_shard: int, start_block: int) -> None:
    blocks = make_blocks()
    m = write_flux_shards(blocks, tmp_path, blocks_per_shard=3)
    if start_shard >= m.total_shards:
        pytest.skip("not enough shards")
    reader = ShardReader(tmp_path)
    full = list(reader.iter_blocks())
    offset = next(i for i, (s, b, _) in enumerate(full) if (s, b) == (start_shard, start_block))
    resumed = list(reader.iter_blocks(start_shard=start_shard, start_block=start_block))
    assert resumed == full[offset:]


def test_resume_checkpoint_json_round_trip(tmp_path: Path) -> None:
    blocks = make_blocks()
    write_flux_shards(blocks, tmp_path, blocks_per_shard=4)
    reader = ShardReader(tmp_path)
    it = reader.iter_blocks()
    consumed = [next(it) for _ in range(7)]
    last_s, last_b, _ = consumed[-1]
    # next position after the last consumed block
    entry = reader.manifest.shards[last_s]
    nxt = (last_s, last_b + 1) if last_b + 1 < entry.blocks_count else (last_s + 1, 0)
    ckpt = json.loads(json.dumps({"start_shard": nxt[0], "start_block": nxt[1]}))
    rest = list(ShardReader(tmp_path).iter_blocks(**ckpt))
    assert [x[2] for x in consumed] + [x[2] for x in rest] == blocks


# ---------------------------------------------------------------------------
# Size vs JSONL
# ---------------------------------------------------------------------------


def _jsonl_bytes(blocks: list[PackedBlock]) -> int:
    return sum(len(json.dumps(b.to_dict(), separators=(",", ":"))) + 1 for b in blocks)


def test_compressed_shards_smaller_than_jsonl(tmp_path: Path) -> None:
    blocks = make_blocks(400, seq_len=512)
    m = write_flux_shards(blocks, tmp_path, compress=True)
    jsonl = _jsonl_bytes(blocks)
    assert m.total_bytes < jsonl
    assert m.total_bytes < 0.6 * jsonl


def test_uncompressed_binary_not_larger_than_jsonl(tmp_path: Path) -> None:
    blocks = make_blocks(400, seq_len=512)
    m = write_flux_shards(blocks, tmp_path, compress=False)
    assert m.total_bytes < _jsonl_bytes(blocks)


def test_compression_reduces_size(tmp_path: Path) -> None:
    blocks = make_blocks(300, seq_len=256)
    c = write_flux_shards(blocks, tmp_path / "c", compress=True)
    u = write_flux_shards(blocks, tmp_path / "u", compress=False)
    assert c.total_bytes < u.total_bytes
    assert read_all(tmp_path / "c") == read_all(tmp_path / "u") == blocks
