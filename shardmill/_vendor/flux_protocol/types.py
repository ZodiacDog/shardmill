# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""Type tags, message kinds and error codes for the FLUX wire format (docs/WIRE_FORMAT.md)."""

from enum import IntEnum


class TypeTag(IntEnum):
    """One byte in front of every encoded value."""

    NULL = 0x00
    FALSE = 0x01
    TRUE = 0x02
    INT = 0x03
    FLOAT = 0x04
    STRING = 0x05
    BYTES = 0x06
    LIST = 0x07
    DICT = 0x08
    STRING_REF = 0x09


class MessageType(IntEnum):
    """Known envelope types. Any byte 0-255 is carried; values 4-255 are "unknown"."""

    GENERIC = 0
    FUNCTION_CALL = 1
    FUNCTION_RESULT = 2
    EVENT = 3


class ErrorCode(IntEnum):
    """Stable error codes. Python and Rust raise the same code for the same input."""

    OK = 0
    BAD_MAGIC = 1
    UNSUPPORTED_VERSION = 2
    TOO_LARGE = 3
    TRUNCATED = 4
    TRAILING_BYTES = 5
    CRC_MISMATCH = 6
    DEPTH_EXCEEDED = 7
    MALFORMED = 8
    UNSUPPORTED_TYPE = 9
    INT_OUT_OF_RANGE = 10
    INVALID_STRING = 11
    INVALID_KEY = 12
    UNKNOWN_MESSAGE_TYPE = 13
    INVALID_MESSAGE_TYPE = 14
    NOT_JSON_COMPATIBLE = 15
    DICTIONARY_MISMATCH = 16
    AUTH_REQUIRED = 17
    AUTH_FAILED = 18
    SESSION_MISMATCH = 19
    UNSUPPORTED_FEATURE = 20
