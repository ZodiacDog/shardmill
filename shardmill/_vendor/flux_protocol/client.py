# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""High-level helper: encode/decode with configured limits, routing, and honest size comparisons."""

from __future__ import annotations

import gzip
import json
from typing import Any, NamedTuple

from . import codec, native, policy
from .codec import DEFAULT_MAX_DEPTH, DEFAULT_MAX_PAYLOAD, Envelope, FluxDictionary, FluxError
from .session import FluxSession
from .types import ErrorCode

BACKENDS = ("auto", "rust", "python")


class Route(NamedTuple):
    """What a host should do with a message type (from policy.route_message)."""

    route: int
    name: str
    reply_expected: bool
    known: bool


class Recommendation(NamedTuple):
    """compression_choice applied to measured facts about one payload."""

    codec: str
    gzip: bool
    needs_binary: bool
    size_class: int
    repetition: bool
    measured_bytes: int


def json_bytes(data: Any) -> bytes:
    """Compact, strict JSON (no NaN/Infinity); raises FluxError(NOT_JSON_COMPATIBLE)."""
    try:
        text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FluxError(f"JSON cannot represent this value: {exc}", ErrorCode.NOT_JSON_COMPATIBLE) from None
    return text.encode("utf-8")


def gzip_bytes(blob: bytes) -> bytes:
    """gzip at level 6 with a zeroed timestamp, so sizes are reproducible."""
    return gzip.compress(blob, compresslevel=6, mtime=0)


def _percent_smaller(base: int, other: int) -> float:
    return 0.0 if base == 0 else round((1.0 - other / base) * 100.0, 1)


class FluxClient:
    """Encode and decode with fixed limits. Defaults: max_depth=64, max_payload=64 MiB.

    backend: "auto" uses the Rust core through ctypes when its shared library is available and
    pure Python otherwise; "rust" requires the library (RuntimeError if missing); "python" never
    loads it. Every backend produces the same bytes, values and error codes.
    dictionary / key: every frame is encoded against the pre-shared dictionary and signed with
    the HMAC-SHA256 key; decoding requires a valid signature when a key is set.
    """

    def __init__(self, *, max_depth: int = DEFAULT_MAX_DEPTH, max_payload: int = DEFAULT_MAX_PAYLOAD,
                 strict_types: bool = False, backend: str = "auto", dictionary: FluxDictionary | None = None,
                 key: bytes | None = None, native_library: str | None = None) -> None:
        codec.check_limits(max_depth, max_payload)
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if dictionary is not None and not isinstance(dictionary, FluxDictionary):
            raise TypeError("dictionary must be a FluxDictionary")
        self.max_depth = max_depth
        self.max_payload = max_payload
        self.strict_types = strict_types
        self.dictionary = dictionary
        self.key = None if key is None else codec.check_key(key)
        self._native = None if backend == "python" else native.native_codec(native_library)
        if backend == "rust" and self._native is None:
            raise RuntimeError("the Rust shared library was not found; build it with 'cargo build --release "
                               "--manifest-path rust/Cargo.toml' or set FLUX_NATIVE_LIB "
                               f"(looked in: {', '.join(native.candidate_paths())})")
        self.backend = "python" if self._native is None else "rust"

    def encode(self, data: Any, message_type: int | None = None) -> bytes:
        """Encode one value; message_type defaults to GENERIC (0)."""
        kind = 0 if message_type is None else message_type
        if self._native is not None:
            return self._native.encode(data, kind, max_depth=self.max_depth, max_payload=self.max_payload,
                                       dictionary=self.dictionary, key=self.key)
        return codec.encode(data, kind, max_depth=self.max_depth, max_payload=self.max_payload,
                            dictionary=self.dictionary, key=self.key)

    def decode(self, blob: bytes) -> Any:
        """Decode a frame and return the value."""
        return self.decode_envelope(blob).payload

    def decode_envelope(self, blob: bytes) -> Envelope:
        """Decode a frame and return Envelope(message_type, payload)."""
        if self._native is not None:
            return self._native.decode_envelope(blob, max_depth=self.max_depth, max_payload=self.max_payload,
                                                strict_types=self.strict_types, dictionary=self.dictionary,
                                                key=self.key)
        return codec.decode_envelope(blob, max_depth=self.max_depth, max_payload=self.max_payload,
                                     strict_types=self.strict_types, dictionary=self.dictionary, key=self.key)

    def session(self, session_id: int, **options: Any) -> FluxSession:
        """A streaming FluxSession with this client's limits, dictionary and key (pure Python)."""
        return FluxSession(session_id, dictionary=self.dictionary, key=self.key, max_depth=self.max_depth,
                           max_payload=self.max_payload, strict_types=self.strict_types, **options)

    @staticmethod
    def route(message_type: int) -> Route:
        """Route for a message type byte (policy.route_message)."""
        route, reply, known = policy.route_message(codec.check_message_type(message_type))
        return Route(route, policy.ROUTE_NAMES[route], bool(reply), bool(known))

    def compare_sizes(self, data: Any) -> dict:
        """Measured sizes: compact JSON, FLUX, and both gzipped.

        Raises FluxError(NOT_JSON_COMPATIBLE) for values JSON cannot carry (bytes, NaN,
        Infinity) instead of reporting a meaningless comparison.
        """
        flux = self.encode(data)
        plain = json_bytes(data)
        json_gz = len(gzip_bytes(plain))
        flux_gz = len(gzip_bytes(flux))
        return {
            "json_bytes": len(plain),
            "flux_bytes": len(flux),
            "reduction_percent": _percent_smaller(len(plain), len(flux)),
            "json_gzip_bytes": json_gz,
            "flux_gzip_bytes": flux_gz,
            "gzip_reduction_percent": _percent_smaller(json_gz, flux_gz),
        }

    def recommend(self, data: Any, *, transport_compresses: bool = False) -> Recommendation:
        """Measure the payload and apply policy.compression_choice (a heuristic, not a guarantee)."""
        stats = codec.encode_payload(data, max_depth=self.max_depth)
        try:
            measured = len(json_bytes(data))
            needs_binary = 0
        except FluxError:
            measured = len(stats.payload)
            needs_binary = 1
        occurrences = stats.unique_strings + stats.string_refs
        repetition = int(stats.string_refs > 0 and stats.string_refs * 4 >= occurrences * 3)
        size_class = policy.size_class_for(measured)
        kind, gz = policy.compression_choice(needs_binary, size_class, repetition, int(transport_compresses))
        return Recommendation("flux" if kind == policy.CODEC_FLUX else "json", bool(gz), bool(needs_binary),
                              size_class, bool(repetition), measured)
