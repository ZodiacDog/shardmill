# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# FLUX: https://github.com/ZodiacDog/FLUX · contributor: Korg (AI assistant)
"""Streaming sessions: string tables that persist across a sequence of frames.

Two peers create a FluxSession with the same session_id, dictionary and learning limits. Each
direction (what this side sends, what it receives) keeps its own table:

    table = dictionary strings (if any) + learned strings

Every frame is encoded against the sender's table, so strings seen in earlier frames travel as
2-3 byte back-references. After a frame is encoded (sender) or decoded and verified (receiver),
both sides apply the same deterministic learning rule to the strings the frame newly defined:

    candidates = new strings whose UTF-8 length <= learn_max_len, in payload order
    if len(learned) + len(candidates) > max_learned:  learned = []   (deterministic reset)
    learned += candidates[:max_learned];  sequence += 1

Frames carry the session id and the sequence number (FLX3 session flag), so a lost, repeated
or reordered frame fails with SESSION_MISMATCH instead of silently desynchronising the tables.
A failed decode changes nothing. The same rule is implemented in rust/src/session.rs and
checked byte-for-byte by scripts/parity.py and vectors/golden.json.
"""

from __future__ import annotations

from typing import Any

from . import codec
from .codec import DEFAULT_MAX_DEPTH, DEFAULT_MAX_PAYLOAD, Envelope, FluxDictionary, FluxError
from .types import ErrorCode

DEFAULT_MAX_LEARNED = 1024
DEFAULT_LEARN_MAX_LEN = 64
MAX_LEARNED_LIMIT = 1 << 20
_U64_MASK = (1 << 64) - 1


class _Direction:
    """One direction's table and sequence number."""

    __slots__ = ("index", "learned", "sequence", "table")

    def __init__(self, dictionary: FluxDictionary | None) -> None:
        self.sequence = 0
        self.learned = 0
        self.table: list[str] = list(dictionary.strings) if dictionary is not None else []
        self.index: dict[str, int] = {s: i for i, s in enumerate(self.table)}


class FluxSession:
    """Stateful encoder/decoder for one ordered stream of frames in each direction."""

    def __init__(self, session_id: int, *, dictionary: FluxDictionary | None = None, key: bytes | None = None,
                 max_learned: int = DEFAULT_MAX_LEARNED, learn_max_len: int = DEFAULT_LEARN_MAX_LEN,
                 max_depth: int = DEFAULT_MAX_DEPTH, max_payload: int = DEFAULT_MAX_PAYLOAD,
                 strict_types: bool = False, require_auth: bool | None = None) -> None:
        if isinstance(session_id, bool) or not isinstance(session_id, int) or not 0 <= session_id <= codec.U32_MAX:
            raise ValueError("session_id must be an int from 0 to 2**32 - 1")
        if isinstance(max_learned, bool) or not isinstance(max_learned, int) \
                or not 0 <= max_learned <= MAX_LEARNED_LIMIT:
            raise ValueError(f"max_learned must be an int from 0 to {MAX_LEARNED_LIMIT}")
        if isinstance(learn_max_len, bool) or not isinstance(learn_max_len, int) or not 0 <= learn_max_len <= 65535:
            raise ValueError("learn_max_len must be an int from 0 to 65535")
        if dictionary is not None and not isinstance(dictionary, FluxDictionary):
            raise TypeError("dictionary must be a FluxDictionary")
        codec.check_limits(max_depth, max_payload)
        self.session_id = session_id
        self.dictionary = dictionary
        self.key = None if key is None else codec.check_key(key)
        self.require_auth = self.key is not None if require_auth is None else bool(require_auth)
        self.max_learned = max_learned
        self.learn_max_len = learn_max_len
        self.max_depth = max_depth
        self.max_payload = max_payload
        self.strict_types = strict_types
        self._tx = _Direction(dictionary)
        self._rx = _Direction(dictionary)

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Forget learned strings and restart both sequence numbers at 0 (both peers must do it)."""
        self._tx = _Direction(self.dictionary)
        self._rx = _Direction(self.dictionary)

    @property
    def tx_sequence(self) -> int:
        return self._tx.sequence

    @property
    def rx_sequence(self) -> int:
        return self._rx.sequence

    @property
    def tx_learned(self) -> int:
        return self._tx.learned

    @property
    def rx_learned(self) -> int:
        return self._rx.learned

    def _learn(self, d: _Direction, new_strings: list[str]) -> None:
        limit = self.learn_max_len
        candidates = [s for s in new_strings if len(s.encode("utf-8")) <= limit]
        if candidates:
            if d.learned + len(candidates) > self.max_learned:
                fresh = _Direction(self.dictionary)
                d.table, d.index, d.learned = fresh.table, fresh.index, 0
            for s in candidates[:self.max_learned]:
                d.index[s] = len(d.table)
                d.table.append(s)
                d.learned += 1
        d.sequence = (d.sequence + 1) & _U64_MASK

    # ---------------------------------------------------------------- frames

    def encode(self, value: Any, message_type: int = 0) -> bytes:
        """Encode the next frame of the outgoing stream."""
        kind = codec.check_message_type(message_type)
        d = self._tx
        frame, new_strings = codec.encode_with_base(
            value, kind, max_depth=self.max_depth, max_payload=self.max_payload, base=d.index,
            dictionary_id=None if self.dictionary is None else self.dictionary.id,
            session=(self.session_id, d.sequence), key=self.key)
        self._learn(d, new_strings)
        return frame

    def decode_envelope(self, data: bytes) -> Envelope:
        """Decode the next frame of the incoming stream (it must be exactly the next one)."""
        d = self._rx
        envelope, _, new_strings = codec.decode_frame(
            codec.as_bytes(data), max_depth=self.max_depth, max_payload=self.max_payload,
            strict_types=self.strict_types, key=self.key, require_auth=self.require_auth,
            dictionary=self.dictionary, session=(self.session_id, d.sequence), base=d.table)
        self._learn(d, new_strings)
        return envelope

    def decode(self, data: bytes) -> Any:
        """Decode the next incoming frame and return only the value."""
        return self.decode_envelope(data).payload

    def __repr__(self) -> str:
        return (f"FluxSession(id={self.session_id}, tx_seq={self._tx.sequence}, rx_seq={self._rx.sequence}, "
                f"dictionary={self.dictionary.id_hex if self.dictionary else None}, signed={self.key is not None})")


__all__ = ["DEFAULT_LEARN_MAX_LEN", "DEFAULT_MAX_LEARNED", "ErrorCode", "FluxError", "FluxSession"]
