# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""The FLUX binary codec (wire format v2 + v3 extension header, reads v1). Layout: docs/WIRE_FORMAT.md.

    FLX2 frame = "FLX2" | message_type | varint payload_length | payload | CRC-32 (4, LE)
    FLX3 frame = "FLX3" | message_type | flags | [dictionary id (4)] | [session id (4, LE) | varint seq]
                 | varint payload_length | payload | CRC-32 (4, LE) | [HMAC-SHA256 tag (32)]

A frame that uses none of the extensions (pre-shared dictionary, streaming session, HMAC
signature) is written as FLX2, byte-for-byte what FLUX 2.0 wrote. The CRC covers every byte
before it; the HMAC tag covers every byte before it, CRC included. v1 frames (b"FLX1",
FLUX 0.2) are still decoded; their CRC covers only the payload.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
import zlib
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from . import policy
from .types import ErrorCode, MessageType, TypeTag

MAGIC_V1 = b"FLX1"
MAGIC_V2 = b"FLX2"
MAGIC_V3 = b"FLX3"
MAGIC = MAGIC_V2
FLAG_DICTIONARY = 0x01
FLAG_SESSION = 0x02
FLAG_SIGNED = 0x04
FLAGS_KNOWN = FLAG_DICTIONARY | FLAG_SESSION | FLAG_SIGNED
DICTIONARY_ID_SIZE = 4
TAG_SIZE = 32
MAX_DICTIONARY_STRINGS = 65536
U32_MAX = (1 << 32) - 1
INT_MIN = -(1 << 63)
INT_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1
DEFAULT_MAX_DEPTH = 64
MAX_DEPTH_LIMIT = 512
DEFAULT_MAX_PAYLOAD = 64 * 1024 * 1024
_DOUBLE = struct.Struct("<d")
_U32 = struct.Struct("<I")
_KNOWN_TYPES = frozenset(int(m) for m in MessageType)

_VERDICT_MESSAGES = {
    ErrorCode.BAD_MAGIC: "not a FLUX frame (bad magic)",
    ErrorCode.UNSUPPORTED_VERSION: "unsupported FLUX version",
    ErrorCode.TOO_LARGE: "declared payload length exceeds max_payload",
    ErrorCode.TRUNCATED: "truncated frame",
    ErrorCode.TRAILING_BYTES: "trailing bytes after the CRC",
    ErrorCode.CRC_MISMATCH: "CRC-32 mismatch",
    ErrorCode.DEPTH_EXCEEDED: "nesting deeper than max_depth",
    ErrorCode.MALFORMED: "malformed payload",
    ErrorCode.DICTIONARY_MISMATCH: "frame needs a pre-shared dictionary this decoder does not have",
    ErrorCode.AUTH_REQUIRED: "frame is not signed but this decoder requires an HMAC-SHA256 signature",
    ErrorCode.AUTH_FAILED: "HMAC-SHA256 signature check failed",
    ErrorCode.SESSION_MISMATCH: "frame does not match this session's id or next sequence number",
    ErrorCode.UNSUPPORTED_FEATURE: "frame sets reserved flag bits",
}


class FluxError(ValueError):
    """Every encode/decode failure. `code` is an ErrorCode shared with the Rust implementation."""

    def __init__(self, message: str, code: int = ErrorCode.MALFORMED) -> None:
        super().__init__(message)
        self.code = ErrorCode(code)


class Envelope(NamedTuple):
    """A decoded frame: the message type byte (a MessageType when known) and the value."""

    message_type: int
    payload: Any

    @property
    def type_name(self) -> str:
        """MessageType name, or "UNKNOWN" for bytes 4-255."""
        return MessageType(self.message_type).name if self.message_type in _KNOWN_TYPES else "UNKNOWN"


class _Fault(Exception):
    """Internal payload error: kind 1 = depth exceeded, 2 = malformed."""

    def __init__(self, kind: int, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def check_limits(max_depth: int, max_payload: int) -> None:
    """Validate the configurable limits (raises ValueError)."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= MAX_DEPTH_LIMIT:
        raise ValueError(f"max_depth must be an int from 1 to {MAX_DEPTH_LIMIT}")
    if isinstance(max_payload, bool) or not isinstance(max_payload, int) or not 0 <= max_payload <= U64_MAX:
        raise ValueError("max_payload must be a non-negative int")


def check_message_type(message_type: int) -> int:
    """Return the message type as a plain int 0-255, or raise INVALID_MESSAGE_TYPE."""
    if isinstance(message_type, bool) or not isinstance(message_type, int) or not 0 <= message_type <= 255:
        raise FluxError(f"message_type must be an int from 0 to 255, got {message_type!r}",
                        ErrorCode.INVALID_MESSAGE_TYPE)
    return int(message_type)


def _put_varint(out: bytearray, n: int) -> None:
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)


def write_varint(n: int) -> bytes:
    """Unsigned LEB128 varint for 0 <= n < 2**64."""
    if not 0 <= n <= U64_MAX:
        raise FluxError("varint out of range", ErrorCode.INT_OUT_OF_RANGE)
    out = bytearray()
    _put_varint(out, n)
    return bytes(out)


def scan_varint(buf: bytes, i: int, end: int) -> tuple[int, int, int]:
    """Read a varint at buf[i:end] -> (value, next index, status).

    status 0 = ok, 1 = truncated, 2 = longer than 10 bytes or above 2**64 - 1,
    3 = non-canonical (a needless trailing 0x00 continuation byte); the value is still valid.
    """
    n = 0
    shift = 0
    for count in range(10):
        if i >= end:
            return 0, i, 1
        byte = buf[i]
        i += 1
        n |= (byte & 0x7F) << shift
        if byte < 0x80:
            if n > U64_MAX:
                return 0, i, 2
            if byte == 0 and count > 0:
                return n, i, 3
            return n, i, 0
        shift += 7
    return 0, i, 2


# --------------------------------------------------------------------------------- encoding


_NO_BASE: Mapping[str, int] = {}


class _Encoder:
    __slots__ = ("base", "base_len", "max_depth", "out", "refs", "strings")

    def __init__(self, max_depth: int, base: Mapping[str, int] | None = None) -> None:
        self.out = bytearray()
        self.strings: dict[str, int] = {}  # strings first defined in this payload -> table index
        self.refs = 0
        self.max_depth = max_depth
        self.base = _NO_BASE if base is None else base  # pre-shared table: dictionary / session
        self.base_len = len(self.base)

    def value(self, value: Any, depth: int) -> None:
        _handler(value)(self, value, depth)

    def string(self, s: str) -> None:
        index = self.strings.get(s)
        if index is None and self.base_len:
            index = self.base.get(s)
        out = self.out
        if index is not None:
            out.append(TypeTag.STRING_REF)
            _put_varint(out, index)
            self.refs += 1
            return
        try:
            raw = s.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise FluxError(f"string is not valid Unicode (lone surrogate?): {exc.reason}",
                            ErrorCode.INVALID_STRING) from None
        self.strings[str.__str__(s)] = self.base_len + len(self.strings)
        out.append(TypeTag.STRING)
        _put_varint(out, len(raw))
        out += raw

    def enter(self, depth: int) -> None:
        if depth >= self.max_depth:
            raise FluxError(f"nesting deeper than max_depth={self.max_depth}", ErrorCode.DEPTH_EXCEEDED)


def _enc_none(enc: _Encoder, value: Any, depth: int) -> None:
    enc.out.append(TypeTag.NULL)


def _enc_bool(enc: _Encoder, value: Any, depth: int) -> None:
    enc.out.append(TypeTag.TRUE if value else TypeTag.FALSE)


def _enc_int(enc: _Encoder, value: Any, depth: int) -> None:
    if not INT_MIN <= value <= INT_MAX:
        raise FluxError(f"integer {value} is outside the signed 64-bit range [-2**63, 2**63 - 1]",
                        ErrorCode.INT_OUT_OF_RANGE)
    value = int(value)
    enc.out.append(TypeTag.INT)
    _put_varint(enc.out, (value << 1) ^ (value >> 63))


def _enc_float(enc: _Encoder, value: Any, depth: int) -> None:
    enc.out.append(TypeTag.FLOAT)
    enc.out += _DOUBLE.pack(value)


def _enc_str(enc: _Encoder, value: Any, depth: int) -> None:
    enc.string(value)


def _enc_bytes(enc: _Encoder, value: Any, depth: int) -> None:
    raw = bytes(value)
    enc.out.append(TypeTag.BYTES)
    _put_varint(enc.out, len(raw))
    enc.out += raw


def _enc_list(enc: _Encoder, value: Any, depth: int) -> None:
    enc.enter(depth)
    enc.out.append(TypeTag.LIST)
    _put_varint(enc.out, len(value))
    for item in value:  # one Python frame per nesting level (see MAX_DEPTH_LIMIT)
        _handler(item)(enc, item, depth + 1)


def _enc_dict(enc: _Encoder, value: Any, depth: int) -> None:
    enc.enter(depth)
    enc.out.append(TypeTag.DICT)
    _put_varint(enc.out, len(value))
    for key, item in value.items():
        if not isinstance(key, str):
            raise FluxError(f"dict keys must be strings, got {type(key).__name__}", ErrorCode.INVALID_KEY)
        enc.string(key)
        _handler(item)(enc, item, depth + 1)


_Handler = Callable[[_Encoder, Any, int], None]
_ENCODERS: dict[type, _Handler] = {
    type(None): _enc_none, bool: _enc_bool, int: _enc_int, float: _enc_float, str: _enc_str,
    bytes: _enc_bytes, bytearray: _enc_bytes, memoryview: _enc_bytes,
    list: _enc_list, tuple: _enc_list, dict: _enc_dict,
}
_SUBCLASS_ORDER: tuple[tuple[type, _Handler], ...] = (
    (bool, _enc_bool), (int, _enc_int), (float, _enc_float), (str, _enc_str),
    (bytes, _enc_bytes), (bytearray, _enc_bytes), (list, _enc_list), (tuple, _enc_list),
    (dict, _enc_dict),
)


def _handler(value: Any) -> _Handler:
    handler = _ENCODERS.get(type(value))
    return handler if handler is not None else _encoder_for_subclass(value)


def _encoder_for_subclass(value: Any) -> _Handler:
    for base, handler in _SUBCLASS_ORDER:
        if isinstance(value, base):
            return handler
    raise FluxError(f"unsupported type: {type(value).__name__}", ErrorCode.UNSUPPORTED_TYPE)


class PayloadStats(NamedTuple):
    payload: bytes
    unique_strings: int
    string_refs: int


# ----------------------------------------------------------------------- pre-shared dictionary


class FluxDictionary:
    """An ordered list of strings that both sides agree on before any frame is sent.

    Entry i is string-table index i in every frame encoded with the dictionary, so a dictionary
    string costs a 2-3 byte back-reference and never travels on the wire. Frames carry the first
    4 bytes of a SHA-256 fingerprint of the list (FluxDictionary.id); a decoder with a different
    or no dictionary rejects the frame with DICTIONARY_MISMATCH instead of misreading it.
    """

    __slots__ = ("_id", "_index", "_strings")

    def __init__(self, strings: Iterable[str]) -> None:
        items = tuple(strings)
        if len(items) > MAX_DICTIONARY_STRINGS:
            raise FluxError(f"a dictionary holds at most {MAX_DICTIONARY_STRINGS} strings", ErrorCode.TOO_LARGE)
        canon = bytearray(b"FLUXDICT")
        _put_varint(canon, len(items))
        index: dict[str, int] = {}
        for s in items:
            if not isinstance(s, str):
                raise FluxError(f"dictionary entries must be strings, got {type(s).__name__}",
                                ErrorCode.INVALID_STRING)
            try:
                raw = s.encode("utf-8")
            except UnicodeEncodeError:
                raise FluxError("dictionary string is not valid Unicode (lone surrogate?)",
                                ErrorCode.INVALID_STRING) from None
            plain = str.__str__(s)
            if plain in index:
                raise FluxError(f"duplicate dictionary string {plain!r}", ErrorCode.INVALID_STRING)
            index[plain] = len(index)
            _put_varint(canon, len(raw))
            canon += raw
        self._strings = tuple(index)
        self._index = index
        self._id = hashlib.sha256(bytes(canon)).digest()[:DICTIONARY_ID_SIZE]

    @property
    def strings(self) -> tuple[str, ...]:
        return self._strings

    @property
    def index(self) -> Mapping[str, int]:
        """string -> table index (read-only view)."""
        return _ReadOnly(self._index)

    @property
    def id(self) -> bytes:
        """4-byte fingerprint: SHA-256("FLUXDICT" | varint count | (varint len | UTF-8)*)[:4]."""
        return self._id

    @property
    def id_hex(self) -> str:
        return self._id.hex()

    def __len__(self) -> int:
        return len(self._strings)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FluxDictionary) and other._strings == self._strings

    def __hash__(self) -> int:
        return hash(self._id)

    def __repr__(self) -> str:
        return f"FluxDictionary({len(self._strings)} strings, id={self.id_hex})"


class _ReadOnly(Mapping[str, int]):
    __slots__ = ("_d",)

    def __init__(self, d: dict[str, int]) -> None:
        self._d = d

    def __getitem__(self, key: str) -> int:
        return self._d[key]

    def __iter__(self) -> Any:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)


def _dictionary_index(dictionary: FluxDictionary | None) -> dict[str, int] | None:
    if dictionary is None:
        return None
    if not isinstance(dictionary, FluxDictionary):
        raise TypeError(f"dictionary must be a FluxDictionary, got {type(dictionary).__name__}")
    return dictionary._index


def check_key(key: Any) -> bytes:
    """Validate an HMAC key: non-empty bytes-like (raises TypeError / FluxError(AUTH_FAILED))."""
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise TypeError(f"HMAC key must be bytes-like, got {type(key).__name__}")
    raw = bytes(key)
    if not raw:
        raise FluxError("HMAC key must not be empty", ErrorCode.AUTH_FAILED)
    return raw


# --------------------------------------------------------------------------------- framing


def _run_encoder(value: Any, max_depth: int, base: Mapping[str, int] | None) -> _Encoder:
    enc = _Encoder(max_depth, base)
    try:
        enc.value(value, 0)
    except RecursionError:  # only reachable when the caller is already deep in the stack
        raise FluxError("Python recursion limit reached while encoding", ErrorCode.DEPTH_EXCEEDED) from None
    return enc


def encode_payload(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH,
                   dictionary: FluxDictionary | None = None) -> PayloadStats:
    """Encode just the payload (no header or CRC) and report string-table statistics."""
    enc = _run_encoder(value, max_depth, _dictionary_index(dictionary))
    return PayloadStats(bytes(enc.out), len(enc.strings), enc.refs)


def build_frame(kind: int, payload: bytes, max_payload: int = DEFAULT_MAX_PAYLOAD, *,
                dictionary_id: bytes | None = None, session: tuple[int, int] | None = None,
                key: bytes | None = None) -> bytes:
    """Wrap an encoded payload: FLX2 without extensions, FLX3 with dictionary/session/signature."""
    if len(payload) > max_payload:
        raise FluxError(f"payload is {len(payload)} bytes, above max_payload={max_payload}",
                        ErrorCode.TOO_LARGE)
    flags = ((FLAG_DICTIONARY if dictionary_id is not None else 0)
             | (FLAG_SESSION if session is not None else 0)
             | (FLAG_SIGNED if key is not None else 0))
    if not flags:
        body = MAGIC_V2 + bytes((kind,)) + write_varint(len(payload)) + payload
        return body + _U32.pack(zlib.crc32(body))
    out = bytearray(MAGIC_V3)
    out.append(kind)
    out.append(flags)
    if dictionary_id is not None:
        out += dictionary_id
    if session is not None:
        out += _U32.pack(session[0])
        _put_varint(out, session[1])
    _put_varint(out, len(payload))
    out += payload
    out += _U32.pack(zlib.crc32(out))
    if key is not None:
        out += hmac.new(key, out, hashlib.sha256).digest()
    return bytes(out)


def encode(value: Any, message_type: int = 0, *, max_depth: int = DEFAULT_MAX_DEPTH,
           max_payload: int = DEFAULT_MAX_PAYLOAD, dictionary: FluxDictionary | None = None,
           key: bytes | None = None) -> bytes:
    """Encode one value as a frame (FLX2; FLX3 when a dictionary or an HMAC key is given)."""
    check_limits(max_depth, max_payload)
    kind = check_message_type(message_type)
    raw_key = None if key is None else check_key(key)
    enc = _run_encoder(value, max_depth, _dictionary_index(dictionary))
    return build_frame(kind, bytes(enc.out), max_payload,
                       dictionary_id=None if dictionary is None else dictionary.id, key=raw_key)


def encode_signed(value: Any, key: bytes, message_type: int = 0, *, max_depth: int = DEFAULT_MAX_DEPTH,
                  max_payload: int = DEFAULT_MAX_PAYLOAD, dictionary: FluxDictionary | None = None) -> bytes:
    """Encode one value as an FLX3 frame with a 32-byte HMAC-SHA256 tag over the whole frame."""
    return encode(value, message_type, max_depth=max_depth, max_payload=max_payload,
                  dictionary=dictionary, key=key)


def encode_with_base(value: Any, kind: int, *, max_depth: int, max_payload: int, base: Mapping[str, int],
                     dictionary_id: bytes | None, session: tuple[int, int] | None,
                     key: bytes | None) -> tuple[bytes, list[str]]:
    """Session helper: encode against a shared string table; also return the newly defined strings."""
    enc = _run_encoder(value, max_depth, base)
    frame = build_frame(kind, bytes(enc.out), max_payload, dictionary_id=dictionary_id, session=session, key=key)
    return frame, list(enc.strings)


# --------------------------------------------------------------------------------- decoding


class _Reader:
    __slots__ = ("base", "base_len", "buf", "end", "i", "max_depth", "strings")

    def __init__(self, buf: bytes, start: int, end: int, max_depth: int,
                 base: tuple[str, ...] | list[str] = ()) -> None:
        self.buf = buf
        self.i = start
        self.end = end
        self.strings: list[str] = []  # strings defined in this payload
        self.max_depth = max_depth
        self.base = base
        self.base_len = len(base)

    def varint(self) -> int:
        i = self.i
        if i < self.end and self.buf[i] < 0x80:
            self.i = i + 1
            return self.buf[i]
        n, self.i, status = scan_varint(self.buf, i, self.end)
        if status == 1:
            raise _Fault(2, "truncated varint")
        if status == 2:
            raise _Fault(2, "varint longer than 64 bits")
        if status == 3:
            raise _Fault(2, "non-canonical varint")
        return n

    def take(self, n: int) -> bytes:
        i = self.i
        if n > self.end - i:
            raise _Fault(2, "length runs past the end of the payload")
        self.i = i + n
        return self.buf[i:i + n]

    def handler(self) -> Callable[[_Reader, int], Any]:
        """Read a type tag and return its decoder (returns before recursing: one frame per level)."""
        i = self.i
        if i >= self.end:
            raise _Fault(2, "truncated value")
        tag = self.buf[i]
        self.i = i + 1
        if tag >= len(_DECODERS):
            raise _Fault(2, f"unknown type tag 0x{tag:02x}")
        return _DECODERS[tag]

    def value(self, depth: int) -> Any:
        return self.handler()(self, depth)

    def enter(self, depth: int) -> None:
        if depth >= self.max_depth:
            raise _Fault(1, f"nesting deeper than max_depth={self.max_depth}")

    def new_string(self) -> str:
        raw = self.take(self.varint())
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise _Fault(2, "invalid UTF-8 in string") from None
        self.strings.append(s)
        return s

    def string_ref(self) -> str:
        index = self.varint()
        if index < self.base_len:
            return self.base[index]
        local = index - self.base_len
        if local >= len(self.strings):
            raise _Fault(2, f"string reference {index} is not in the string table")
        return self.strings[local]


def _dec_null(r: _Reader, depth: int) -> Any:
    return None


def _dec_false(r: _Reader, depth: int) -> Any:
    return False


def _dec_true(r: _Reader, depth: int) -> Any:
    return True


def _dec_int(r: _Reader, depth: int) -> Any:
    z = r.varint()
    return (z >> 1) ^ -(z & 1)


def _dec_float(r: _Reader, depth: int) -> Any:
    return _DOUBLE.unpack(r.take(8))[0]


def _dec_string(r: _Reader, depth: int) -> Any:
    return r.new_string()


def _dec_bytes(r: _Reader, depth: int) -> Any:
    return bytes(r.take(r.varint()))


def _dec_list(r: _Reader, depth: int) -> Any:
    r.enter(depth)
    n = r.varint()
    if n > r.end - r.i:
        raise _Fault(2, "list count exceeds the remaining payload")
    items = []
    for _ in range(n):  # a plain loop: list comprehensions add a frame per level before Python 3.12
        items.append(r.handler()(r, depth + 1))
    return items


def _dec_dict(r: _Reader, depth: int) -> Any:
    r.enter(depth)
    n = r.varint()
    if n > (r.end - r.i) // 2:
        raise _Fault(2, "dict count exceeds the remaining payload")
    out: dict[str, Any] = {}
    buf = r.buf
    for _ in range(n):
        if r.i >= r.end:
            raise _Fault(2, "truncated value")
        tag = buf[r.i]
        r.i += 1
        if tag == TypeTag.STRING:
            key = r.new_string()
        elif tag == TypeTag.STRING_REF:
            key = r.string_ref()
        else:
            raise _Fault(2, "dict key is not a string")
        if key in out:
            raise _Fault(2, f"duplicate dict key {key!r}")
        out[key] = r.handler()(r, depth + 1)
    return out


def _dec_string_ref(r: _Reader, depth: int) -> Any:
    return r.string_ref()


_DECODERS: tuple[Callable[[_Reader, int], Any], ...] = (
    _dec_null, _dec_false, _dec_true, _dec_int, _dec_float, _dec_string, _dec_bytes,
    _dec_list, _dec_dict, _dec_string_ref,
)


class FrameHeader(NamedTuple):
    version: int
    message_type: int
    payload_start: int
    payload_end: int
    flags: int = 0
    dictionary_id: bytes | None = None
    session_id: int | None = None
    sequence: int | None = None


def _raise_verdict(verdict: int, detail: str | None = None) -> None:
    code = ErrorCode(verdict)
    raise FluxError(detail or _VERDICT_MESSAGES[code], code)


def _magic_state(buf: bytes) -> tuple[int, int, int]:
    """-> (magic_state, length_state, version)."""
    head = buf[:4]
    if head == MAGIC_V2:
        return 0, 0, 2
    if head == MAGIC_V3:
        return 0, 0, 3
    if head == MAGIC_V1:
        return 0, 0, 1
    if len(head) < 4 and (MAGIC_V2.startswith(head) or MAGIC_V1.startswith(head)):
        return 0, 1, 0
    if head[:3] == b"FLX":
        return 2, 0, 0
    return 1, 0, 0


class _Scan:
    """Header fields and gate states gathered by _scan_header."""

    __slots__ = ("canon_issue", "complete", "detail", "dictionary_id", "end", "flags", "length_state",
                 "magic_state", "message_type", "oversize", "payload_state", "sequence", "session_id",
                 "start", "version")

    def __init__(self) -> None:
        self.magic_state = self.length_state = self.oversize = self.payload_state = 0
        self.version = self.message_type = self.flags = self.start = self.end = 0
        self.complete = False
        self.detail: str | None = None
        self.canon_issue: str | None = None
        self.dictionary_id: bytes | None = None
        self.session_id: int | None = None
        self.sequence: int | None = None


def _scan_header(buf: bytes, max_payload: int) -> _Scan:
    """Parse magic, flags, extension fields and length; stop at the first structural problem."""
    sc = _Scan()
    sc.magic_state, sc.length_state, sc.version = _magic_state(buf)
    n = len(buf)
    if sc.magic_state or sc.length_state:
        return sc
    if n < 5:
        sc.length_state = 1
        return sc
    sc.message_type = buf[4]
    i = 5
    if sc.version == 3:
        if n < 6:
            sc.length_state = 1
            return sc
        flags = sc.flags = buf[5]
        i = 6
        if flags & ~FLAGS_KNOWN & 0xFF:
            sc.magic_state = 3
            return sc
        if flags == 0:
            sc.canon_issue = "FLX3 frame with no flags (such a frame is written as FLX2)"
        if flags & FLAG_DICTIONARY:
            if n < i + DICTIONARY_ID_SIZE:
                sc.length_state = 1
                return sc
            sc.dictionary_id = buf[i:i + DICTIONARY_ID_SIZE]
            i += DICTIONARY_ID_SIZE
        if flags & FLAG_SESSION:
            if n < i + 4:
                sc.length_state = 1
                return sc
            sc.session_id = _U32.unpack_from(buf, i)[0]
            seq, i, status = scan_varint(buf, i + 4, n)
            if status == 1:
                sc.length_state = 1
                return sc
            if status == 2:
                sc.payload_state, sc.detail = 2, "session sequence number longer than 64 bits"
                return sc
            if status == 3 and sc.canon_issue is None:
                sc.canon_issue = "non-canonical session sequence number"
            sc.sequence = seq
    length, start, status = scan_varint(buf, i, n)
    if status == 1:
        sc.length_state = 1
        return sc
    if status == 2 or length > max_payload:
        sc.oversize = 1
        return sc
    if status == 3 and sc.canon_issue is None:
        sc.canon_issue = "non-canonical payload length"
    if length == 0 and sc.canon_issue is None:
        sc.canon_issue = "empty payload (a frame carries exactly one value)"
    end = start + length
    total = end + 4 + (TAG_SIZE if sc.flags & FLAG_SIGNED else 0)
    if n < total:
        sc.length_state = 1
    elif n > total:
        sc.length_state = 2
    else:
        sc.start, sc.end, sc.complete = start, end, True
    return sc


def _context_state(sc: _Scan, dictionary_id: bytes | None,
                   session: tuple[int, int] | None) -> tuple[int, str | None]:
    """1 = dictionary mismatch, 2 = session mismatch (see policy.frame_verdict)."""
    if sc.flags & FLAG_DICTIONARY and sc.dictionary_id != dictionary_id:
        have = dictionary_id.hex() if dictionary_id is not None else "none"
        frame_id = sc.dictionary_id.hex() if sc.dictionary_id is not None else "?"
        return 1, f"frame uses dictionary {frame_id}, this decoder has {have}"
    if session is not None:
        if dictionary_id is not None and not sc.flags & FLAG_DICTIONARY:
            return 1, f"session uses dictionary {dictionary_id.hex()} but the frame carries none"
        if not sc.flags & FLAG_SESSION:
            return 2, "session decoder got a frame that is not part of a session"
        if sc.session_id != session[0]:
            return 2, f"frame belongs to session {sc.session_id}, expected {session[0]}"
        if sc.sequence != session[1]:
            return 2, f"frame has sequence number {sc.sequence}, expected {session[1]}"
    elif sc.flags & FLAG_SESSION:
        return 2, "frame belongs to a streaming session; decode it with FluxSession"
    return 0, None


def read_header(buf: bytes, max_payload: int = DEFAULT_MAX_PAYLOAD, *, key: bytes | None = None,
                require_auth: bool = False, dictionary_id: bytes | None = None,
                session: tuple[int, int] | None = None) -> FrameHeader:
    """Check magic, flags, size, length, signature, CRC and context through policy.frame_verdict."""
    sc = _scan_header(buf, max_payload)
    crc_ok, auth_state, context_state = 1, 0, 0
    payload_state, detail = sc.payload_state, sc.detail
    auth_detail = context_detail = None
    if sc.complete:
        end = sc.end
        if sc.flags & FLAG_SIGNED:
            if key is None:
                auth_state, auth_detail = 2, "frame is signed but no key was given to verify it"
            elif not hmac.compare_digest(hmac.new(key, buf[:end + 4], hashlib.sha256).digest(), buf[end + 4:]):
                auth_state = 2
        elif require_auth:
            auth_state = 1
        covered = buf[:end] if sc.version >= 2 else buf[sc.start:end]
        crc_ok = int(zlib.crc32(covered) == _U32.unpack_from(buf, end)[0])
        context_state, context_detail = _context_state(sc, dictionary_id, session)
        if sc.canon_issue is not None:
            payload_state, detail = 2, sc.canon_issue
    verdict = policy.frame_verdict(sc.magic_state, sc.length_state, sc.oversize, crc_ok, payload_state,
                                   auth_state, context_state)
    if verdict:
        if verdict == ErrorCode.MALFORMED:
            _raise_verdict(verdict, detail)
        if verdict == ErrorCode.AUTH_FAILED:
            _raise_verdict(verdict, auth_detail)
        if verdict in (ErrorCode.DICTIONARY_MISMATCH, ErrorCode.SESSION_MISMATCH):
            _raise_verdict(verdict, context_detail)
        _raise_verdict(verdict)
    return FrameHeader(sc.version, sc.message_type, sc.start, sc.end, sc.flags, sc.dictionary_id,
                       sc.session_id, sc.sequence)


def as_bytes(data: Any) -> bytes:
    """bytes / bytearray / memoryview -> bytes (TypeError otherwise)."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(f"FLUX frames are bytes-like, got {type(data).__name__}")


def decode_frame(buf: bytes, *, max_depth: int, max_payload: int, strict_types: bool, key: bytes | None,
                 require_auth: bool, dictionary: FluxDictionary | None,
                 session: tuple[int, int] | None = None,
                 base: tuple[str, ...] | list[str] | None = None) -> tuple[Envelope, FrameHeader, list[str]]:
    """Shared decode path -> (envelope, header, strings newly defined in the payload).

    base None means: the dictionary's strings when the frame carries the dictionary flag.
    """
    _dictionary_index(dictionary)
    header = read_header(buf, max_payload, key=key, require_auth=require_auth,
                         dictionary_id=None if dictionary is None else dictionary.id, session=session)
    if strict_types and header.message_type not in _KNOWN_TYPES:
        raise FluxError(f"unknown message type {header.message_type}", ErrorCode.UNKNOWN_MESSAGE_TYPE)
    if base is None:
        base = dictionary.strings if dictionary is not None and header.flags & FLAG_DICTIONARY else ()
    reader = _Reader(buf, header.payload_start, header.payload_end, max_depth, base)
    value: Any = None
    try:
        value = reader.value(0)
        if reader.i != reader.end:
            raise _Fault(2, "unconsumed bytes after the value")
    except _Fault as fault:
        verdict = policy.frame_verdict(0, 0, 0, 1, fault.kind)
        _raise_verdict(verdict, fault.message)
    except RecursionError:  # only reachable when the caller is already deep in the stack
        _raise_verdict(ErrorCode.DEPTH_EXCEEDED, "Python recursion limit reached while decoding")
    kind: int = MessageType(header.message_type) if header.message_type in _KNOWN_TYPES else header.message_type
    return Envelope(kind, value), header, reader.strings


def decode_envelope(data: bytes, *, max_depth: int = DEFAULT_MAX_DEPTH,
                    max_payload: int = DEFAULT_MAX_PAYLOAD, strict_types: bool = False,
                    dictionary: FluxDictionary | None = None, key: bytes | None = None,
                    require_auth: bool | None = None) -> Envelope:
    """Decode a frame -> Envelope(message_type, payload).

    strict_types=True rejects message types outside MessageType (UNKNOWN_MESSAGE_TYPE).
    dictionary: needed for frames encoded with one (else DICTIONARY_MISMATCH).
    key: verifies HMAC-SHA256 signed frames; with a key, unsigned frames are rejected
    (AUTH_REQUIRED) unless require_auth=False.
    """
    check_limits(max_depth, max_payload)
    raw_key = None if key is None else check_key(key)
    need_auth = raw_key is not None if require_auth is None else bool(require_auth)
    envelope, _, _ = decode_frame(as_bytes(data), max_depth=max_depth, max_payload=max_payload,
                                  strict_types=strict_types, key=raw_key, require_auth=need_auth,
                                  dictionary=dictionary)
    return envelope


def decode(data: bytes, *, max_depth: int = DEFAULT_MAX_DEPTH, max_payload: int = DEFAULT_MAX_PAYLOAD,
           dictionary: FluxDictionary | None = None, key: bytes | None = None) -> Any:
    """Decode a frame and return only the value (backwards compatible with FLUX 0.2)."""
    return decode_envelope(data, max_depth=max_depth, max_payload=max_payload, dictionary=dictionary,
                           key=key).payload


def decode_signed(data: bytes, key: bytes, *, max_depth: int = DEFAULT_MAX_DEPTH,
                  max_payload: int = DEFAULT_MAX_PAYLOAD, strict_types: bool = False,
                  dictionary: FluxDictionary | None = None) -> Envelope:
    """Decode a frame that must carry a valid HMAC-SHA256 tag for key."""
    return decode_envelope(data, max_depth=max_depth, max_payload=max_payload, strict_types=strict_types,
                           dictionary=dictionary, key=key, require_auth=True)
