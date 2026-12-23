# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""FLUX: a compact binary encoding for JSON-like values (Python implementation)."""

from .client import FluxClient, Recommendation, Route
from .codec import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_PAYLOAD,
    INT_MAX,
    INT_MIN,
    Envelope,
    FluxDictionary,
    FluxError,
    decode,
    decode_envelope,
    decode_signed,
    encode,
    encode_signed,
)
from .session import FluxSession
from .types import ErrorCode, MessageType, TypeTag

__version__ = "2.1.0"
__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_PAYLOAD",
    "INT_MAX",
    "INT_MIN",
    "Envelope",
    "ErrorCode",
    "FluxClient",
    "FluxDictionary",
    "FluxError",
    "FluxSession",
    "MessageType",
    "Recommendation",
    "Route",
    "TypeTag",
    "__version__",
    "decode",
    "decode_envelope",
    "decode_signed",
    "encode",
    "encode_signed",
]
