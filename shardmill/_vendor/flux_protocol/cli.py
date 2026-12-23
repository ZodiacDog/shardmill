# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""`flux-py` / `python -m flux_protocol`: encode, decode and inspect FLUX frames.

  flux-py encode [--type N] [--tagged] [--hex] [EXT] < value.json > frame.flx
  flux-py decode [--tagged] [--hex] [--max-depth N] [--strict-types] [EXT] < frame.flx
  flux-py inspect [--hex] [--dict FILE] [--key HEX] < frame.flx
  EXT: --dict FILE (JSON array of strings)  --key HEX (HMAC-SHA256 key)  --backend auto|rust|python
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import codec, policy
from .client import FluxClient
from .codec import FluxDictionary, FluxError
from .tagged import from_tagged, to_tagged
from .types import MessageType


def _read_input(as_hex: bool) -> bytes:
    raw = sys.stdin.buffer.read()
    return bytes.fromhex(raw.decode("ascii").strip()) if as_hex else raw


def _write_frame(frame: bytes, as_hex: bool) -> None:
    if as_hex:
        sys.stdout.write(frame.hex() + "\n")
    else:
        sys.stdout.buffer.write(frame)


def _stats(value: Any, depth: int = 1, acc: dict | None = None) -> dict:
    acc = acc if acc is not None else {"values": 0, "max_depth": 0}
    acc["values"] += 1
    if isinstance(value, (list, dict)):
        acc["max_depth"] = max(acc["max_depth"], depth)
        for item in value.values() if isinstance(value, dict) else value:
            _stats(item, depth + 1, acc)
    return acc


def _load_dictionary(path: str | None) -> FluxDictionary | None:
    if path is None:
        return None
    with open(path, encoding="utf-8") as handle:
        words = json.load(handle)
    if not isinstance(words, list):
        raise ValueError(f"{path}: expected a JSON array of strings")
    return FluxDictionary(words)


def _inspect(frame: bytes, dictionary: FluxDictionary | None = None, key: bytes | None = None) -> dict:
    report: dict[str, Any] = {"frame_bytes": len(frame)}
    try:
        header = codec.read_header(frame, key=key, dictionary_id=None if dictionary is None else dictionary.id,
                                   require_auth=key is not None)
    except FluxError as exc:
        report.update(ok=False, error=exc.code.name, detail=str(exc))
        return report
    route, reply, known = policy.route_message(header.message_type)
    stats = None
    try:
        value = codec.decode(frame, dictionary=dictionary, key=key)
        stats = _stats(value)
        stats["unique_strings"] = codec.encode_payload(value).unique_strings
        report["ok"] = True
    except FluxError as exc:
        report.update(ok=False, error=exc.code.name, detail=str(exc))
    names = {int(m): m.name for m in MessageType}
    if header.flags:
        report.update(flags=header.flags, signed=bool(header.flags & codec.FLAG_SIGNED))
    if header.dictionary_id is not None:
        report["dictionary_id"] = header.dictionary_id.hex()
    if header.session_id is not None:
        report.update(session_id=header.session_id, sequence=header.sequence)
    report.update(version=header.version, message_type=header.message_type,
                  message_type_name=names.get(header.message_type, "UNKNOWN"),
                  route=policy.ROUTE_NAMES[route], reply_expected=bool(reply), known_type=bool(known),
                  payload_bytes=header.payload_end - header.payload_start, stats=stats)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flux-py", description="FLUX binary codec (Python)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encode", help="JSON on stdin -> FLUX frame on stdout")
    enc.add_argument("--type", type=int, default=0, help="message type byte 0-255")
    enc.add_argument("--tagged", action="store_true", help="read the lossless tagged JSON form")
    enc.add_argument("--hex", action="store_true", help="write hex instead of raw bytes")
    dec = sub.add_parser("decode", help="FLUX frame on stdin -> JSON on stdout")
    dec.add_argument("--tagged", action="store_true", help="write the lossless tagged JSON form")
    dec.add_argument("--hex", action="store_true", help="read hex instead of raw bytes")
    dec.add_argument("--max-depth", type=int, default=codec.DEFAULT_MAX_DEPTH)
    dec.add_argument("--strict-types", action="store_true")
    ins = sub.add_parser("inspect", help="describe a frame")
    ins.add_argument("--hex", action="store_true")
    for p in (enc, dec, ins):
        p.add_argument("--dict", help="pre-shared dictionary: JSON array of strings")
        p.add_argument("--key", help="HMAC-SHA256 key as hex (sign / verify)")
    for p in (enc, dec):
        p.add_argument("--backend", choices=("auto", "rust", "python"), default="auto")
    args = parser.parse_args(argv)
    try:
        dictionary = _load_dictionary(args.dict)
        key = bytes.fromhex(args.key) if args.key else None
        if args.cmd == "encode":
            obj = json.loads(sys.stdin.read())
            value = from_tagged(obj) if args.tagged else obj
            client = FluxClient(backend=args.backend, dictionary=dictionary, key=key)
            _write_frame(client.encode(value, args.type), args.hex)
        elif args.cmd == "decode":
            client = FluxClient(max_depth=args.max_depth, strict_types=args.strict_types, backend=args.backend,
                                dictionary=dictionary, key=key)
            value = client.decode(_read_input(args.hex))
            out = to_tagged(value) if args.tagged else value
            print(json.dumps(out, ensure_ascii=False, allow_nan=args.tagged))
        else:
            print(json.dumps(_inspect(_read_input(args.hex), dictionary, key), indent=2))
    except FluxError as exc:
        print(f"error {exc.code.name}: {exc}", file=sys.stderr)
        return 1
    except (TypeError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
