# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Deterministic real BPE tokenizers (Hugging Face tokenizer.json, GPT-2 vocab/merges, built-in BPE).

Python and Rust (rust/src/tokenizer.rs) share the exact same GPT-2 byte-to-unicode table,
pre-tokenizer state machine, special-token splitter, and rank-ordered BPE merge algorithm,
so both languages produce identical token IDs for any loaded or built-in BPE tokenizer.
"""

from __future__ import annotations

import json
import os
import unicodedata
from functools import lru_cache
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    """Minimal protocol shared by SimpleTokenizer and BPETokenizer."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_id(self) -> int: ...

    def encode(self, text: str, *, add_eos: bool = False) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


def bytes_to_unicode() -> dict[int, str]:
    """Return the standard GPT-2 256-byte to Unicode character bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


_BYTE_ENCODER: dict[int, str] = bytes_to_unicode()
_BYTE_DECODER: dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


@lru_cache(maxsize=None)
def _unicode_category(ch: str) -> str:
    return unicodedata.category(ch)


def _is_letter(ch: str) -> bool:
    """Unicode letter (regex \\p{L}), as used by the GPT-2 pre-tokenizer."""
    return _unicode_category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    """Unicode number (regex \\p{N}), as used by the GPT-2 pre-tokenizer."""
    return _unicode_category(ch).startswith("N")


# The Unicode White_Space characters matched by the regex crate's \\s (used by GPT-2 / tiktoken).
_GPT2_WHITESPACE: frozenset[str] = frozenset(
    "\t\n\x0b\x0c\r \x85\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _is_gpt2_space(ch: str) -> bool:
    return ch in _GPT2_WHITESPACE


def pretokenize(text: str) -> list[str]:
    """GPT-2 pre-tokenizer, matching the reference regex exactly.

    Implements::

        '(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+

    as used by GPT-2, tiktoken (gpt2 encoding), and Hugging Face ``ByteLevel``
    pre-tokenizers with ``use_regex=True``. Contractions are case-sensitive, a
    single leading ASCII space joins the following word, and in a whitespace run
    followed by a non-space character the last whitespace character joins that
    next piece. rust/src/tokenizer.rs implements the identical state machine.
    """
    pieces: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        # 1. Contractions: 's 'd 'm 't 'll 've 're
        if text[i] == "'":
            two = text[i + 1 : i + 3]
            one = text[i + 1 : i + 2]
            if two in ("ll", "ve", "re"):
                pieces.append(text[i : i + 3])
                i += 3
                continue
            if one in ("s", "d", "m", "t"):
                pieces.append(text[i : i + 2])
                i += 2
                continue

        ch = text[i]
        # 2-4. Optional single leading space, then letters, numbers, or other symbols
        j = i
        if ch == " " and i + 1 < n and not _is_gpt2_space(text[i + 1]):
            j = i + 1
        if j < n:
            c = text[j]
            if _is_letter(c):
                k = j
                while k < n and _is_letter(text[k]):
                    k += 1
                pieces.append(text[i:k])
                i = k
                continue
            if _is_number(c):
                k = j
                while k < n and _is_number(text[k]):
                    k += 1
                pieces.append(text[i:k])
                i = k
                continue
            if not _is_gpt2_space(c):
                k = j
                while (
                    k < n
                    and not _is_gpt2_space(text[k])
                    and not _is_letter(text[k])
                    and not _is_number(text[k])
                ):
                    k += 1
                pieces.append(text[i:k])
                i = k
                continue

        # 5-6. Whitespace runs
        if _is_gpt2_space(ch):
            k = i
            while k < n and _is_gpt2_space(text[k]):
                k += 1
            if k < n and k - i > 1:
                # \\s+(?!\\S): the final whitespace char starts the next piece
                k -= 1
            pieces.append(text[i:k])
            i = k
            continue

        # Unreachable: every character is a letter, number, whitespace, or symbol.
        pieces.append(ch)
        i += 1
    return pieces


# Built-in deterministic byte-level BPE merges (shared identically with rust/src/tokenizer.rs).
BUILTIN_BPE_MERGES: tuple[tuple[str, str], ...] = (
    ("Ġ", "t"),
    ("h", "e"),
    ("i", "n"),
    ("Ġ", "a"),
    ("e", "r"),
    ("Ġ", "o"),
    ("r", "e"),
    ("o", "n"),
    ("a", "t"),
    ("e", "n"),
    ("Ġ", "th"),
    ("Ġt", "he"),
    ("a", "n"),
    ("i", "t"),
    ("o", "r"),
    ("e", "s"),
    ("i", "s"),
    ("t", "i"),
    ("a", "r"),
    ("a", "l"),
    ("Ġ", "s"),
    ("Ġ", "i"),
    ("i", "ng"),
    ("n", "g"),
    ("e", "d"),
    ("o", "u"),
    ("t", "o"),
    ("Ġ", "c"),
    ("Ġ", "p"),
    ("Ġ", "d"),
    ("Ġ", "f"),
    ("Ġ", "m"),
    ("Ġ", "w"),
    ("Ġ", "b"),
    ("Ġ", "r"),
    ("Ġ", "l"),
    ("Ġ", "in"),
    ("Ġ", "of"),
    ("o", "f"),
    ("Ġ", "to"),
    ("Ġ", "and"),
    ("an", "d"),
    ("Ġa", "nd"),
    ("t", "h"),
    ("Ġth", "e"),
    ("Ġo", "f"),
    ("Ġi", "n"),
    ("Ġt", "o"),
    ("s", "t"),
    ("n", "t"),
    ("r", "o"),
    ("l", "e"),
    ("c", "o"),
    ("d", "e"),
    ("r", "a"),
    ("l", "i"),
    ("n", "e"),
    ("m", "e"),
    ("s", "e"),
    ("c", "e"),
    ("v", "e"),
    ("t", "e"),
    ("o", "m"),
    ("c", "h"),
    ("s", "h"),
    ("p", "r"),
    ("t", "r"),
    ("u", "n"),
    ("a", "s"),
    ("i", "o"),
    ("io", "n"),
    ("ti", "on"),
    ("a", "ti"),
    ("ati", "on"),
    ("Ġ", "for"),
    ("f", "or"),
    ("Ġf", "or"),
    ("Ġ", "is"),
    ("Ġi", "s"),
    ("Ġ", "on"),
    ("Ġo", "n"),
    ("Ġ", "with"),
    ("w", "it"),
    ("wit", "h"),
    ("Ġw", "ith"),
    ("Ġ", "that"),
    ("th", "at"),
    ("Ġth", "at"),
    ("Ġ", "the"),
    ("Ġ", "data"),
    ("d", "at"),
    ("dat", "a"),
    ("Ġd", "ata"),
    ("t", "ok"),
    ("o", "k"),
    ("ok", "en"),
    ("t", "oken"),
    ("Ġ", "token"),
    ("m", "od"),
    ("mod", "el"),
    ("e", "l"),
    ("Ġm", "odel"),
    ("t", "rain"),
    ("tr", "ai"),
    ("a", "i"),
    ("trai", "n"),
    ("train", "ing"),
    ("s", "eq"),
    ("e", "q"),
    ("seq", "u"),
    ("u", "en"),
    ("uen", "ce"),
    ("p", "ac"),
    ("a", "c"),
    ("pac", "k"),
    ("pack", "ing"),
    ("s", "har"),
    ("sh", "ar"),
    ("shar", "d"),
    ("d", "oc"),
    ("o", "c"),
    ("doc", "um"),
    ("u", "m"),
    ("docum", "ent"),
    ("en", "t"),
    ("Ġ", "de"),
    ("Ġd", "e"),
    ("Ġ", "re"),
    ("Ġr", "e"),
    ("Ġ", "co"),
    ("Ġc", "o"),
    ("Ġ", "pr"),
    ("Ġp", "r"),
    ("Ġ", "st"),
    ("Ġs", "t"),
    ("Ġ", "be"),
    ("b", "e"),
    ("Ġb", "e"),
    ("Ġ", "by"),
    ("b", "y"),
    ("Ġb", "y"),
    ("Ġ", "as"),
    ("Ġa", "s"),
    ("Ġ", "at"),
    ("Ġa", "t"),
    ("Ġ", "or"),
    ("Ġo", "r"),
    ("Ġ", "an"),
    ("Ġa", "n"),
    ("Ġ", "it"),
    ("Ġi", "t"),
    ("Ġ", "we"),
    ("w", "e"),
    ("Ġw", "e"),
    ("d", "ef"),
    ("e", "f"),
    ("r", "et"),
    ("ret", "ur"),
    ("u", "r"),
    ("retur", "n"),
    ("i", "mp"),
    ("m", "p"),
    ("imp", "or"),
    ("impor", "t"),
    ("f", "un"),
    ("fun", "c"),
    ("func", "tion"),
    ("Ġ", "0"),
    ("0", "0"),
    ("1", "0"),
    ("2", "0"),
    ("Ċ", "Ċ"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
)

BUILTIN_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
)


class BPETokenizer:
    """Byte-level BPE tokenizer compatible with Hugging Face tokenizer.json and GPT-2 files.

    Produces token IDs bit-for-bit identical to rust/src/tokenizer.rs.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        merges: Sequence[tuple[str, str]],
        *,
        special_tokens: dict[str, int] | None = None,
        eos_token: str = "<|endoftext|>",
        pad_token: str = "<|pad|>",
    ) -> None:
        self.vocab: dict[str, int] = dict(vocab)
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.merges: tuple[tuple[str, str], ...] = tuple(merges)
        self._bpe_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.special_tokens: dict[str, int] = dict(special_tokens or {})
        for tok, tid in self.special_tokens.items():
            self.vocab.setdefault(tok, tid)
            self.id_to_token.setdefault(tid, tok)
        # Longest special token first for greedy deterministic matching
        self._special_sorted: list[str] = sorted(
            self.special_tokens.keys(), key=lambda s: (-len(s), s)
        )
        self._eos_token = eos_token
        self._pad_token = pad_token
        self._cache: dict[str, tuple[str, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eos_id(self) -> int:
        if self._eos_token in self.vocab:
            return self.vocab[self._eos_token]
        if "<|eos|>" in self.vocab:
            return self.vocab["<|eos|>"]
        if "</s>" in self.vocab:
            return self.vocab["</s>"]
        return max(self.vocab.values(), default=0)

    @property
    def pad_id(self) -> int:
        if self._pad_token in self.vocab:
            return self.vocab[self._pad_token]
        return self.eos_id

    @classmethod
    def builtin(cls) -> BPETokenizer:
        """Build the self-contained deterministic byte-level BPE tokenizer.

        Matches rust::tokenizer::BpeTokenizer::builtin() token-for-token.
        """
        vocab: dict[str, int] = {}
        # 0..255: byte alphabet in GPT-2 byte-to-unicode order (b = 0..255)
        for b in range(256):
            vocab[_BYTE_ENCODER[b]] = b
        next_id = 256
        valid_merges: list[tuple[str, str]] = []
        for a, b in BUILTIN_BPE_MERGES:
            if a in vocab and b in vocab:
                merged = a + b
                if merged not in vocab:
                    vocab[merged] = next_id
                    next_id += 1
                valid_merges.append((a, b))
        specials: dict[str, int] = {}
        for tok in BUILTIN_SPECIAL_TOKENS:
            vocab[tok] = next_id
            specials[tok] = next_id
            next_id += 1
        return cls(vocab, valid_merges, special_tokens=specials)

    @classmethod
    def from_hf_json(cls, path: str | os.PathLike[str]) -> BPETokenizer:
        """Load a Hugging Face tokenizer.json file (BPE model)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = raw.get("model") or {}
        mtype = model.get("type", "BPE")
        if mtype and mtype != "BPE":
            raise ValueError(f"Unsupported Hugging Face tokenizer model type: {mtype!r} (expected 'BPE')")
        vocab = {str(k): int(v) for k, v in (model.get("vocab") or {}).items()}
        merges_raw = model.get("merges") or []
        merges: list[tuple[str, str]] = []
        for item in merges_raw:
            if isinstance(item, str):
                parts = item.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merges.append((str(item[0]), str(item[1])))
        specials: dict[str, int] = {}
        for entry in raw.get("added_tokens") or []:
            content = str(entry["content"])
            tid = int(entry["id"])
            vocab[content] = tid
            if entry.get("special", False):
                specials[content] = tid
        return cls(vocab, merges, special_tokens=specials)

    @classmethod
    def from_gpt2_files(
        cls,
        vocab_path: str | os.PathLike[str],
        merges_path: str | os.PathLike[str],
        *,
        special_tokens: dict[str, int] | None = None,
    ) -> BPETokenizer:
        """Load classic GPT-2 vocab.json + merges.txt files."""
        vocab_raw = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        vocab = {str(k): int(v) for k, v in vocab_raw.items()}
        merges: list[tuple[str, str]] = []
        for line in Path(merges_path).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(" ")
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))
        specials = dict(special_tokens or {})
        if not specials and "<|endoftext|>" in vocab:
            specials["<|endoftext|>"] = vocab["<|endoftext|>"]
        return cls(vocab, merges, special_tokens=specials)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 512,
        special_tokens: Sequence[str] = BUILTIN_SPECIAL_TOKENS,
        min_pair_freq: int = 2,
    ) -> BPETokenizer:
        """Train a deterministic byte-level BPE tokenizer from scratch on an iterable of texts."""
        base_size = 256 + len(special_tokens)
        if vocab_size < base_size:
            raise ValueError(f"vocab_size must be >= {base_size} (256 bytes + special tokens)")

        vocab: dict[str, int] = {_BYTE_ENCODER[b]: b for b in range(256)}
        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for piece in pretokenize(text):
                encoded = tuple(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
                if encoded:
                    word_freqs[encoded] += 1

        merges: list[tuple[str, str]] = []
        next_id = 256
        target_merges = vocab_size - base_size

        for _ in range(target_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for j in range(len(word) - 1):
                    pair_counts[(word[j], word[j + 1])] += freq
            if not pair_counts:
                break
            # Deterministic tie-breaking: highest frequency, then lexicographically smallest pair
            best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < min_pair_freq:
                break
            merges.append(best_pair)
            merged_tok = best_pair[0] + best_pair[1]
            vocab[merged_tok] = next_id
            next_id += 1

            # Apply merge to word_freqs
            new_freqs: Counter[tuple[str, ...]] = Counter()
            a, b = best_pair
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    new_freqs[word] += freq
                    continue
                out: list[str] = []
                i = 0
                wlen = len(word)
                while i < wlen:
                    if i + 1 < wlen and word[i] == a and word[i + 1] == b:
                        out.append(merged_tok)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                new_freqs[tuple(out)] += freq
            word_freqs = new_freqs

        specials: dict[str, int] = {}
        for tok in special_tokens:
            if tok not in vocab:
                vocab[tok] = next_id
                next_id += 1
            specials[tok] = vocab[tok]

        return cls(vocab, merges, special_tokens=specials)

    def to_hf_json(self, path: str | os.PathLike[str]) -> None:
        """Save this tokenizer in Hugging Face tokenizer.json format (loadable by Python & Rust)."""
        payload = {
            "version": "1.0",
            "added_tokens": [
                {
                    "id": tid,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
                for tok, tid in sorted(self.special_tokens.items(), key=lambda kv: kv[1])
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "model": {
                "type": "BPE",
                "vocab": self.vocab,
                "merges": [f"{a} {b}" for a, b in self.merges],
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._cache[token] = res
            return res

        ranks = self._bpe_ranks
        while len(word) > 1:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        if len(self._cache) < 65536:
            self._cache[token] = res
        return res

    def _split_special(self, text: str) -> list[tuple[bool, str]]:
        """Split text into (is_special, chunk) segments."""
        if not self._special_sorted:
            return [(False, text)] if text else []
        segments: list[tuple[bool, str]] = []
        n = len(text)
        i = 0
        buf_start = 0
        while i < n:
            matched: str | None = None
            for sp in self._special_sorted:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                if i > buf_start:
                    segments.append((False, text[buf_start:i]))
                segments.append((True, matched))
                i += len(matched)
                buf_start = i
            else:
                i += 1
        if buf_start < n:
            segments.append((False, text[buf_start:n]))
        return segments

    def encode(self, text: str, *, add_eos: bool = False) -> list[int]:
        """Encode UTF-8 text into deterministic BPE token IDs."""
        ids: list[int] = []
        for is_special, seg in self._split_special(text):
            if is_special:
                ids.append(self.special_tokens[seg])
                continue
            for piece in pretokenize(seg):
                byte_str = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(byte_str):
                    tid = self.vocab.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Fallback to individual byte tokens if a custom vocab omitted a symbol
                        for ch in bpe_tok:
                            btid = self.vocab.get(ch)
                            if btid is not None:
                                ids.append(btid)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode BPE token IDs back into a UTF-8 string."""
        chunks: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tok = self.id_to_token.get(int(tid))
            if tok is None:
                continue
            if tok in self.special_tokens:
                if byte_buf:
                    chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                chunks.append(tok)
                continue
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    byte_buf.append(b)
        if byte_buf:
            chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(chunks)


def load_tokenizer(spec: str | os.PathLike[str] = "builtin-bpe") -> BPETokenizer:
    """Load a BPE tokenizer from 'builtin-bpe', a tokenizer.json path, or a directory with vocab.json+merges.txt."""
    if str(spec) in ("builtin", "builtin-bpe", "bpe"):
        return BPETokenizer.builtin()
    p = Path(spec)
    if p.is_dir():
        if (p / "tokenizer.json").is_file():
            return BPETokenizer.from_hf_json(p / "tokenizer.json")
        if (p / "vocab.json").is_file() and (p / "merges.txt").is_file():
            return BPETokenizer.from_gpt2_files(p / "vocab.json", p / "merges.txt")
        raise FileNotFoundError(f"No tokenizer.json or vocab.json+merges.txt in {p}")
    return BPETokenizer.from_hf_json(p)
