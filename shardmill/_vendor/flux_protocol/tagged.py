# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""Lossless JSON view of FLUX values, shared with the Rust CLI (`flux-rs --tagged`).

    null / true / false      -> themselves
    int                      -> a JSON number without a fraction
    float                    -> {"f64": "<16 hex digits of the IEEE-754 bits, big-endian>"}
    str                      -> a JSON string
    bytes                    -> {"bytes": "<hex>"}
    list                     -> a JSON array
    dict                     -> {"dict": [[key, value], ...]}   (order kept)

The golden vectors (vectors/golden.json) and the cross-language parity checks use this form, so
NaN, -0.0, bytes and key order survive the trip through JSON exactly.
"""

from __future__ import annotations

import struct
from typing import Any

_BITS = struct.Struct(">Q")
_DOUBLE = struct.Struct(">d")


def to_tagged(value: Any) -> Any:
    """FLUX value -> tagged JSON-compatible object."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return {"f64": _BITS.unpack(_DOUBLE.pack(value))[0].to_bytes(8, "big").hex()}
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": bytes(value).hex()}
    if isinstance(value, (list, tuple)):
        return [to_tagged(v) for v in value]
    if isinstance(value, dict):
        return {"dict": [[k, to_tagged(v)] for k, v in value.items()]}
    raise TypeError(f"not a FLUX value: {type(value).__name__}")


def from_tagged(obj: Any) -> Any:
    """Tagged JSON-compatible object -> FLUX value."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        raise ValueError("tagged form writes floats as {'f64': hex}")
    if isinstance(obj, list):
        return [from_tagged(v) for v in obj]
    if isinstance(obj, dict) and len(obj) == 1:
        (tag, body), = obj.items()
        if tag == "f64":
            return _DOUBLE.unpack(bytes.fromhex(body))[0]
        if tag == "bytes":
            return bytes.fromhex(body)
        if tag == "dict":
            out = {}
            for key, val in body:
                if not isinstance(key, str):
                    raise ValueError("tagged dict keys must be strings")
                out[key] = from_tagged(val)
            return out
    raise ValueError(f"not a tagged FLUX value: {obj!r}")
