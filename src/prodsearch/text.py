"""Text normalisation, tokenisation and feature hashing for English, Spanish and Japanese.

English and Spanish are split into words. Japanese has no spaces, so runs of kana and
kanji are turned into character bigrams, while Latin words inside Japanese text
(brands, model numbers such as "iphone 13") stay whole words.

The neural model does not use a fixed vocabulary. Like Amazon's semantic product search
model (Nigam et al., KDD 2019), every text becomes a bag of hashed word unigrams, word
bigrams and character trigrams, so unseen words, typos and model numbers still map to
learned embeddings.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from typing import Iterable

import numpy as np

_CJK = "぀-ヿㇰ-ㇿ㐀-䶿一-鿿ｦ-ﾟ"
_TOKEN_RE = re.compile(rf"[{_CJK}]+|[^\W_{_CJK}]+", re.UNICODE)
_CJK_RE = re.compile(rf"^[{_CJK}]+$")
_NUM_RE = re.compile(r"\d")

NEGATION_WORDS = {
    "us": {"without", "no", "not", "non", "free", "except", "excluding"},
    "es": {"sin", "no", "libre", "excepto"},
    "jp": {"なし", "無し", "不要", "以外", "ない", "フリー", "無"},
}


def normalize(text: str | None) -> str:
    """NFKC-normalise (full-width to half-width, etc.) and lowercase."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", str(text)).lower()


def is_cjk(token: str) -> bool:
    return bool(_CJK_RE.match(token))


def tokenize(text: str | None) -> list[str]:
    """Split normalised text into word tokens; CJK runs become character bigrams."""
    out: list[str] = []
    for run in _TOKEN_RE.findall(normalize(text)):
        if is_cjk(run):
            if len(run) == 1:
                out.append(run)
            else:
                out.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            out.append(run)
    return out


def has_digit(token: str) -> bool:
    return bool(_NUM_RE.search(token))


class FeatureHasher:
    """Maps a text to hashed ids of unigrams, bigrams and char trigrams.

    Id 0 is reserved for padding, so ids lie in [1, n_buckets). A cache from string to id
    makes repeated n-grams cheap; the hash itself (CRC32) is deterministic across runs and
    machines, unlike Python's built-in ``hash``.
    """

    def __init__(self, n_buckets: int = 2**19, max_features: int = 256, char_ngrams: bool = True):
        self.n_buckets = int(n_buckets)
        self.max_features = int(max_features)
        self.char_ngrams = char_ngrams
        self._cache: dict[str, int] = {}

    def _id(self, gram: str) -> int:
        h = self._cache.get(gram)
        if h is None:
            h = zlib.crc32(gram.encode("utf-8")) % (self.n_buckets - 1) + 1
            if len(self._cache) < 5_000_000:
                self._cache[gram] = h
        return h

    def grams(self, tokens: list[str]) -> list[str]:
        grams = ["w:" + t for t in tokens]
        grams += ["b:" + a + " " + b for a, b in zip(tokens, tokens[1:])]
        if self.char_ngrams:
            for t in tokens:
                if len(t) > 2 and not is_cjk(t):
                    padded = "#" + t + "#"
                    grams += ["c:" + padded[i : i + 3] for i in range(len(padded) - 2)]
        return grams

    def ids(self, text: str | None) -> list[int]:
        grams = self.grams(tokenize(text))[: self.max_features]
        return [self._id(g) for g in grams] or [0]

    def encode_many(self, texts: Iterable[str | None]) -> tuple[np.ndarray, np.ndarray]:
        """Encode texts into a flat id array plus offsets (the EmbeddingBag layout)."""
        flat: list[int] = []
        offsets: list[int] = []
        for t in texts:
            offsets.append(len(flat))
            flat.extend(self.ids(t))
        return np.asarray(flat, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def product_text(title: str | None, brand: str | None, color: str | None) -> str:
    """The product text the neural model reads: title, then brand and colour."""
    parts = [p for p in (title, brand, color) if p]
    return " ".join(str(p) for p in parts)
