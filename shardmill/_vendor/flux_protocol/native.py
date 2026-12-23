# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""Optional native backend: the Rust core (rust/, cdylib) called through the stdlib ctypes.

Nothing here is required: when the shared library is absent everything falls back to the pure
Python codec. Build it with `cargo build --release --manifest-path rust/Cargo.toml`; it is
found via $FLUX_NATIVE_LIB, next to this package, or in rust/target/release of a source checkout.

How values cross the boundary: Python's C-accelerated json module turns the value into compact
JSON text, Rust parses it, encodes the frame and hands the bytes back (decode is the reverse).
So the native path is exact only for values plain JSON can carry. Everything else (bytes, NaN,
Infinity, non-string dict keys, subclasses of containers or scalars, nesting deeper than
max_depth) and every error goes through the pure Python codec instead, so results and error
codes are always identical to codec.encode / codec.decode_envelope.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from typing import Any

from . import codec
from .codec import DEFAULT_MAX_DEPTH, DEFAULT_MAX_PAYLOAD, Envelope, FluxDictionary, FluxError
from .types import ErrorCode, MessageType

ABI_VERSION = 1
_LIB_NAMES = {"darwin": "libflux_protocol.dylib", "win32": "flux_protocol.dll"}
LIB_NAME = _LIB_NAMES.get(sys.platform, "libflux_protocol.so")
_HERE = os.path.dirname(os.path.abspath(__file__))
_KNOWN = frozenset(int(m) for m in MessageType)
_CONTAINERS = (dict, list, tuple)
_SCALARS = frozenset((str, int, float, bool, type(None)))


class _Buf(ctypes.Structure):
    _fields_ = (("ptr", ctypes.c_void_p), ("len", ctypes.c_size_t), ("cap", ctypes.c_size_t))


class _Options(ctypes.Structure):
    _fields_ = (("max_depth", ctypes.c_uint32), ("strict_types", ctypes.c_uint8), ("require_auth", ctypes.c_uint8),
                ("max_payload", ctypes.c_uint64), ("key", ctypes.c_void_p), ("key_len", ctypes.c_size_t),
                ("dictionary", ctypes.c_void_p))


def candidate_paths() -> list[str]:
    """Where the shared library is looked for, in order."""
    paths = []
    env = os.environ.get("FLUX_NATIVE_LIB")
    if env:
        paths.append(env)
    paths.append(os.path.join(_HERE, LIB_NAME))
    paths.append(os.path.join(os.path.dirname(_HERE), "rust", "target", "release", LIB_NAME))
    return paths


def find_library() -> str | None:
    """Path of the first existing candidate library, or None."""
    for path in candidate_paths():
        if os.path.isfile(path):
            return path
    return None


class NativeLib:
    """Thin ctypes wrapper over the C ABI in rust/src/ffi.rs."""

    def __init__(self, path: str) -> None:
        lib = ctypes.CDLL(path)
        lib.flux_abi_version.restype = ctypes.c_uint32
        lib.flux_abi_version.argtypes = ()
        if lib.flux_abi_version() != ABI_VERSION:
            raise OSError(f"{path}: C ABI version {lib.flux_abi_version()}, expected {ABI_VERSION}")
        lib.flux_version.restype = ctypes.c_char_p
        lib.flux_version.argtypes = ()
        buf_p = ctypes.POINTER(_Buf)
        lib.flux_encode_raw.restype = ctypes.c_int32
        lib.flux_encode_raw.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint8,
                                        ctypes.POINTER(_Options), buf_p)
        lib.flux_decode_raw.restype = ctypes.c_int32
        lib.flux_decode_raw.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_Options), buf_p,
                                        ctypes.POINTER(ctypes.c_uint8))
        lib.flux_free_buf.restype = None
        lib.flux_free_buf.argtypes = (_Buf,)
        lib.flux_dict_new.restype = ctypes.c_int32
        lib.flux_dict_new.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), buf_p)
        lib.flux_dict_id.restype = ctypes.c_int32
        lib.flux_dict_id.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
        lib.flux_dict_free.restype = None
        lib.flux_dict_free.argtypes = (ctypes.c_void_p,)
        lib.flux_hmac_sha256.restype = ctypes.c_int32
        lib.flux_hmac_sha256.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
                                         ctypes.c_char_p)
        self.path = path
        self._lib = lib
        self._dicts: dict[bytes, tuple[tuple[str, ...], int]] = {}
        self.version = lib.flux_version().decode()

    def _take(self, buf: _Buf) -> bytes:
        try:
            return ctypes.string_at(buf.ptr, buf.len) if buf.ptr else b""
        finally:
            self._lib.flux_free_buf(buf)

    @staticmethod
    def _check(status: int, message: bytes) -> None:
        if status > 0:
            raise FluxError(message.decode("utf-8", "replace"), ErrorCode(status))
        if status < 0:
            raise OSError(f"native FLUX call failed with status {status}")

    def encode_json(self, text: bytes, message_type: int, options: _Options) -> bytes:
        """JSON text -> frame (raises FluxError with the Rust error code)."""
        buf = _Buf()
        status = self._lib.flux_encode_raw(text, len(text), message_type, ctypes.byref(options), ctypes.byref(buf))
        out = self._take(buf)
        self._check(status, out)
        return out

    def decode_json(self, frame: bytes, options: _Options) -> tuple[int, bytes]:
        """frame -> (message type, JSON text) (raises FluxError with the Rust error code)."""
        buf = _Buf()
        kind = ctypes.c_uint8(0)
        status = self._lib.flux_decode_raw(frame, len(frame), ctypes.byref(options), ctypes.byref(buf),
                                           ctypes.byref(kind))
        out = self._take(buf)
        self._check(status, out)
        return kind.value, out

    def dictionary_handle(self, dictionary: FluxDictionary) -> int:
        """Native handle for a dictionary (built once per dictionary, freed with this object)."""
        cached = self._dicts.get(dictionary.id)
        if cached is not None and (cached[0] is dictionary.strings or cached[0] == dictionary.strings):
            return cached[1]
        text = json.dumps(list(dictionary.strings), ensure_ascii=True).encode("ascii")
        handle = ctypes.c_void_p()
        err = _Buf()
        status = self._lib.flux_dict_new(text, len(text), ctypes.byref(handle), ctypes.byref(err))
        message = self._take(err)
        self._check(status, message)
        native_id = ctypes.create_string_buffer(4)
        self._lib.flux_dict_id(handle, native_id)
        if native_id.raw != dictionary.id:  # pragma: no cover - would be a Rust/Python divergence
            self._lib.flux_dict_free(handle)
            raise OSError("native dictionary fingerprint differs from Python's")
        if cached is not None:
            self._lib.flux_dict_free(ctypes.c_void_p(cached[1]))
        assert handle.value is not None
        self._dicts[dictionary.id] = (dictionary.strings, handle.value)
        return handle.value

    def hmac_sha256(self, key: bytes, data: bytes) -> bytes:
        """The Rust HMAC-SHA256 (for cross-checking against hashlib/hmac)."""
        out = ctypes.create_string_buffer(32)
        self._check(self._lib.flux_hmac_sha256(key, len(key), data, len(data), out), b"")
        return out.raw

    def __del__(self) -> None:
        lib = getattr(self, "_lib", None)
        for _, handle in getattr(self, "_dicts", {}).values():
            if lib is not None:
                lib.flux_dict_free(ctypes.c_void_p(handle))


_loaded: dict[str, NativeLib | None] = {}


def load(path: str | None = None) -> NativeLib | None:
    """Load (once) and return the native library, or None when it is not available."""
    target = path or find_library()
    if target is None:
        return None
    if target not in _loaded:
        try:
            _loaded[target] = NativeLib(target)
        except OSError:
            _loaded[target] = None
    return _loaded[target]


def available() -> bool:
    """True when the Rust shared library can be loaded."""
    return load() is not None


def plain_json_safe(value: Any, max_depth: int) -> bool:
    """True when json.dumps carries this value exactly as FLUX would (else use the Python codec).

    Exact built-in types only, string keys only, nesting within max_depth. NaN/Infinity are
    caught later by json.dumps(allow_nan=False).
    """
    stack: list[tuple[Any, int]] = [(value, 0)]
    pop, push = stack.pop, stack.append
    while stack:
        item, depth = pop()
        kind = type(item)
        if kind is dict:
            if depth >= max_depth:
                return False
            for key, child in item.items():
                if type(key) is not str:
                    return False
                ckind = type(child)
                if ckind is dict or ckind is list or ckind is tuple:
                    push((child, depth + 1))
                elif ckind not in _SCALARS:
                    return False
        elif kind is list or kind is tuple:
            if depth >= max_depth:
                return False
            for child in item:
                ckind = type(child)
                if ckind is dict or ckind is list or ckind is tuple:
                    push((child, depth + 1))
                elif ckind not in _SCALARS:
                    return False
        elif kind not in _SCALARS:
            return False
    return True


class NativeCodec:
    """codec.encode / codec.decode_envelope with the Rust core doing the work where it can.

    Same signatures, same bytes, same values, same error codes as the pure Python codec.
    """

    def __init__(self, lib: NativeLib) -> None:
        self.lib = lib
        self._options: dict[tuple[Any, ...], tuple[_Options, Any]] = {}

    def _opts(self, max_depth: int, max_payload: int, strict_types: bool, require_auth: bool,
              dictionary: FluxDictionary | None, key: bytes | None) -> _Options:
        cache_key = (max_depth, max_payload, strict_types, require_auth, key,
                     None if dictionary is None else (dictionary.id, dictionary.strings))
        hit = self._options.get(cache_key)
        if hit is not None:
            return hit[0]
        key_buf = None if key is None else ctypes.create_string_buffer(key, len(key))
        opts = _Options(max_depth, int(strict_types), int(require_auth), max_payload,
                        None if key_buf is None else ctypes.cast(key_buf, ctypes.c_void_p).value,
                        0 if key is None else len(key),
                        None if dictionary is None else self.lib.dictionary_handle(dictionary))
        if len(self._options) > 64:
            self._options.clear()
        self._options[cache_key] = (opts, key_buf)  # keep key_buf alive with the struct
        return opts

    def encode(self, value: Any, message_type: int = 0, *, max_depth: int = DEFAULT_MAX_DEPTH,
               max_payload: int = DEFAULT_MAX_PAYLOAD, dictionary: FluxDictionary | None = None,
               key: bytes | None = None) -> bytes:
        codec.check_limits(max_depth, max_payload)
        kind = codec.check_message_type(message_type)
        raw_key = None if key is None else codec.check_key(key)
        if dictionary is not None and not isinstance(dictionary, FluxDictionary):
            raise TypeError(f"dictionary must be a FluxDictionary, got {type(dictionary).__name__}")
        if plain_json_safe(value, max_depth):
            try:
                text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
            except (TypeError, ValueError, RecursionError):
                text = None
            if text is not None:
                opts = self._opts(max_depth, max_payload, False, False, dictionary, raw_key)
                try:
                    return self.lib.encode_json(text, kind, opts)
                except FluxError:
                    pass  # the Python codec raises the canonical error below
        return codec.encode(value, kind, max_depth=max_depth, max_payload=max_payload, dictionary=dictionary,
                            key=raw_key)

    def decode_envelope(self, data: bytes, *, max_depth: int = DEFAULT_MAX_DEPTH,
                        max_payload: int = DEFAULT_MAX_PAYLOAD, strict_types: bool = False,
                        dictionary: FluxDictionary | None = None, key: bytes | None = None,
                        require_auth: bool | None = None) -> Envelope:
        codec.check_limits(max_depth, max_payload)
        raw_key = None if key is None else codec.check_key(key)
        need_auth = raw_key is not None if require_auth is None else bool(require_auth)
        buf = codec.as_bytes(data)
        if dictionary is not None and not isinstance(dictionary, FluxDictionary):
            raise TypeError(f"dictionary must be a FluxDictionary, got {type(dictionary).__name__}")
        opts = self._opts(max_depth, max_payload, strict_types, need_auth, dictionary, raw_key)
        try:
            kind, text = self.lib.decode_json(buf, opts)
        except FluxError:
            # NOT_JSON_COMPATIBLE payloads decode losslessly in Python; real errors re-raise there
            return codec.decode_envelope(buf, max_depth=max_depth, max_payload=max_payload,
                                         strict_types=strict_types, dictionary=dictionary, key=raw_key,
                                         require_auth=need_auth)
        value = json.loads(text)
        return Envelope(MessageType(kind) if kind in _KNOWN else kind, value)

    def decode(self, data: bytes, **kwargs: Any) -> Any:
        return self.decode_envelope(data, **kwargs).payload


def native_codec(path: str | None = None) -> NativeCodec | None:
    """A NativeCodec over the loaded library, or None when it is not available."""
    lib = load(path)
    return None if lib is None else NativeCodec(lib)


__all__ = ["LIB_NAME", "NativeCodec", "NativeLib", "available", "candidate_paths", "find_library", "load",
           "native_codec", "plain_json_safe"]
