"""Lexical relevance: BM25 per product field plus hand-built match features.

BM25 statistics (document frequency, average length) are computed per locale over the
product catalogue of that locale, the way an inverted index for one marketplace would be.

Run: ``python -m prodsearch.lexical`` (writes ``artifacts/lexical_features.parquet``)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.utils import murmurhash3_32

from .config import ART_DIR
from .text import NEGATION_WORDS, has_digit, tokenize

FIELDS = ("title", "brand", "color", "bullets")


N_FEATURES = 2**21


def _vectorizer(analyzer) -> HashingVectorizer:
    # Hashed term counts: no vocabulary to hold in memory, identical columns for every field.
    return HashingVectorizer(analyzer=analyzer, n_features=N_FEATURES, alternate_sign=False,
                             norm=None, dtype=np.float32)


def term_counts(texts, analyzer=tokenize) -> sp.csr_matrix:
    return _vectorizer(analyzer).transform(texts).tocsr()


def counts_from_tokens(token_lists: list[list[str]]) -> sp.csr_matrix:
    """Same matrix as ``term_counts`` for already tokenised text, without the vectoriser's
    per-call overhead (used for the handful of query tokens in a live request)."""
    indptr, indices = [0], []
    for toks in token_lists:
        indices.extend(abs(murmurhash3_32(t, seed=0)) % N_FEATURES for t in toks)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    m = sp.csr_matrix((data, np.asarray(indices, dtype=np.int32), np.asarray(indptr)),
                      shape=(len(token_lists), N_FEATURES))
    m.sum_duplicates()
    return m


def binary(m: sp.csr_matrix) -> sp.csr_matrix:
    b = m.copy()
    b.data[:] = 1.0
    return b


@dataclass
class FieldStats:
    """Document frequencies and average length of one field over a locale's catalogue."""

    cols: np.ndarray  # hashed term ids with df > 0, sorted
    df: np.ndarray
    n_docs: int
    avgdl: float

    @classmethod
    def from_counts(cls, D: sp.csr_matrix) -> "FieldStats":
        df = np.bincount(D.indices, minlength=D.shape[1])
        cols = np.flatnonzero(df)
        dl = np.asarray(D.sum(1)).ravel()
        return cls(cols.astype(np.int64), df[cols].astype(np.int64), int(D.shape[0]),
                   max(float(dl.mean()), 1e-6))

    def idf(self, terms: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.cols, terms)
        pos = np.minimum(pos, len(self.cols) - 1)
        df = np.where(self.cols[pos] == terms, self.df[pos], 0)
        return np.log1p((self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)


def bm25_weights(D: sp.csr_matrix, stats: FieldStats | None = None, k1: float = 1.2,
                 b: float = 0.75) -> sp.csr_matrix:
    """Turn a document-term count matrix into per-term BM25 weights.

    ``stats`` holds the catalogue statistics; when omitted they come from ``D`` itself.
    """
    stats = stats or FieldStats.from_counts(D)
    dl = np.asarray(D.sum(1)).ravel()
    rows = np.repeat(np.arange(D.shape[0]), np.diff(D.indptr))
    norm = k1 * (1 - b + b * dl[rows] / stats.avgdl)
    w = D.data * (k1 + 1) / (D.data + norm) * stats.idf(D.indices.astype(np.int64))
    return sp.csr_matrix((w.astype(np.float32), D.indices, D.indptr), shape=D.shape)


def rowdot(A: sp.csr_matrix, ai: np.ndarray, B: sp.csr_matrix, bi: np.ndarray,
           chunk: int = 50_000) -> np.ndarray:
    """sum_j A[ai[k], j] * B[bi[k], j] for every k, in chunks to bound memory."""
    out = np.empty(len(ai), dtype=np.float32)
    for s in range(0, len(ai), chunk):
        out[s:s + chunk] = np.asarray(A[ai[s:s + chunk]].multiply(B[bi[s:s + chunk]]).sum(1)).ravel()
    return out


def bm25_scores(query_texts, doc_texts, q_index, d_index) -> np.ndarray:
    """BM25 of each (query, document) pair; IDF comes from ``doc_texts``."""
    W = bm25_weights(term_counts(doc_texts))
    Q = binary(term_counts(query_texts))
    return rowdot(Q, q_index, W, d_index)


FEATURE_NAMES = [f"bm25_{f}" for f in FIELDS] + [
    "bm25_all", "overlap_title", "overlap_all", "brand_in_query", "color_in_query", "number_match",
    "query_has_negation", "negated_all_present", "query_len", "title_len"]


class LexicalScorer:
    """BM25 and match features for one marketplace.

    ``fit`` reads the catalogue once (like building an inverted index); ``features`` then
    scores any (query, product) pairs, in batch or for a single live request.
    """

    def __init__(self, locale: str):
        self.locale = locale
        self.stats: dict[str, FieldStats] = {}

    def fit(self, products: pd.DataFrame) -> "LexicalScorer":
        D_all = None
        for field in FIELDS:
            D = term_counts(products[field].tolist())
            self.stats[field] = FieldStats.from_counts(D)
            D_all = D if D_all is None else D_all + D
        self.stats["all"] = FieldStats.from_counts(D_all)
        return self

    @staticmethod
    def product_counts(products: pd.DataFrame) -> dict[str, sp.csr_matrix]:
        """Hashed term counts per field. Depends only on the products, so it can be cached."""
        return {field: term_counts(products[field].tolist()) for field in FIELDS}

    def features(self, queries: list[str], qi: np.ndarray, products: pd.DataFrame,
                 di: np.ndarray, counts: dict[str, sp.csr_matrix] | None = None) -> dict[str, np.ndarray]:
        """Features for pairs (queries[qi[k]], products[di[k]]).

        ``counts`` may hold precomputed ``product_counts(products)`` (the online ranker caches
        them per product, the way product embeddings are cached).
        """
        counts = counts if counts is not None else self.product_counts(products)
        out: dict[str, np.ndarray] = {}
        q_tok = [tokenize(q) for q in queries]
        Qb = binary(counts_from_tokens(q_tok))
        q_len = np.asarray(Qb.sum(1)).ravel()
        D_all = None
        bins = {}
        for field in FIELDS:
            D = counts[field]
            out[f"bm25_{field}"] = rowdot(Qb, qi, bm25_weights(D, self.stats[field]), di)
            bins[field] = binary(D)
            D_all = D if D_all is None else D_all + D
        out["bm25_all"] = rowdot(Qb, qi, bm25_weights(D_all, self.stats["all"]), di)
        all_b = binary(D_all)
        del D_all

        safe_len = np.maximum(q_len[qi], 1)
        out["overlap_title"] = rowdot(Qb, qi, bins["title"], di) / safe_len
        out["overlap_all"] = rowdot(Qb, qi, all_b, di) / safe_len
        brand_len = np.asarray(bins["brand"].sum(1)).ravel()[di]
        out["brand_in_query"] = ((brand_len > 0) & (rowdot(Qb, qi, bins["brand"], di) >= brand_len)).astype(np.float32)
        out["color_in_query"] = (rowdot(Qb, qi, bins["color"], di) > 0).astype(np.float32)

        Qnum = binary(counts_from_tokens([[t for t in toks if has_digit(t)] for toks in q_tok]))
        n_num = np.asarray(Qnum.sum(1)).ravel()[qi]
        hit = rowdot(Qnum, qi, all_b, di)
        out["number_match"] = np.where(n_num > 0, hit / np.maximum(n_num, 1), -1.0)

        neg = NEGATION_WORDS.get(self.locale, set())
        Qneg = binary(counts_from_tokens([[t for t in toks if t in neg] for toks in q_tok]))
        Qrest = binary(counts_from_tokens([[t for t in toks if t not in neg] for toks in q_tok]))
        has_neg = np.asarray(Qneg.sum(1)).ravel()[qi] > 0
        rest_len = np.asarray(Qrest.sum(1)).ravel()[qi]
        all_rest = rowdot(Qrest, qi, all_b, di) >= rest_len
        out["query_has_negation"] = has_neg.astype(np.float32)
        out["negated_all_present"] = (has_neg & all_rest).astype(np.float32)
        out["query_len"] = q_len[qi].astype(np.float32)
        out["title_len"] = np.asarray(bins["title"].sum(1)).ravel()[di].astype(np.float32)
        return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}

    def save(self, path) -> None:
        arrays = {}
        for f, st in self.stats.items():
            arrays[f"{f}__cols"], arrays[f"{f}__df"] = st.cols, st.df
            arrays[f"{f}__meta"] = np.asarray([st.n_docs, st.avgdl], dtype=np.float64)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path, locale: str) -> "LexicalScorer":
        z = np.load(path)
        sc = cls(locale)
        for f in list(FIELDS) + ["all"]:
            n_docs, avgdl = z[f"{f}__meta"]
            sc.stats[f] = FieldStats(z[f"{f}__cols"], z[f"{f}__df"], int(n_docs), float(avgdl))
        return sc


def pair_features(pairs: pd.DataFrame, products: pd.DataFrame, save_dir=None) -> pd.DataFrame:
    """Lexical features for every pair. ``pairs`` needs query_id, query, locale, pidx."""
    t0 = time.time()
    cols = {name: np.zeros(len(pairs), dtype=np.float32) for name in FEATURE_NAMES}
    for locale in sorted(pairs["locale"].unique()):
        m = (pairs["locale"] == locale).to_numpy()
        sub = pairs.loc[m]
        prod = products[products["locale"] == locale]
        scorer = LexicalScorer(locale).fit(prod)
        if save_dir is not None:
            scorer.save(save_dir / f"lexical_stats_{locale}.npz")
        local_idx = pd.Series(np.arange(len(prod)), index=prod["pidx"].to_numpy())
        di = local_idx.loc[sub["pidx"].to_numpy()].to_numpy()
        queries = sub.drop_duplicates("query_id")[["query_id", "query"]]
        q_local = pd.Series(np.arange(len(queries)), index=queries["query_id"].to_numpy())
        qi = q_local.loc[sub["query_id"].to_numpy()].to_numpy()
        for name, values in scorer.features(queries["query"].tolist(), qi, prod, di).items():
            cols[name][m] = values
        print(f"  {locale}: {m.sum():,} pairs, {time.time() - t0:.0f}s", flush=True)
    print(f"lexical features for {len(pairs):,} pairs in {time.time() - t0:.0f}s")
    return pd.DataFrame(cols, index=pairs.index)


def add_listwise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per-query normalised copies of score columns (rank, gap to best, z-score).

    A ranker sees one candidate at a time, so it helps to tell it how a product compares to
    the other products shown for the same query.
    """
    g = df.groupby("query_id")
    for c in cols:
        df[f"{c}_rank"] = g[c].rank(ascending=False, method="average").astype(np.float32)
        df[f"{c}_gap"] = (df[c] - g[c].transform("max")).astype(np.float32)
        std = g[c].transform("std").fillna(0).replace(0, 1)
        df[f"{c}_z"] = ((df[c] - g[c].transform("mean")) / std).astype(np.float32)
    df["list_size"] = g["query_id"].transform("size").astype(np.float32)
    return df


def main() -> None:
    pairs = pd.read_parquet(ART_DIR / "pairs.parquet")
    products = pd.read_parquet(ART_DIR / "products.parquet")
    products = products[products["in_small"]]  # catalogue of the reduced version
    feats = pair_features(pairs, products, save_dir=ART_DIR)
    feats.insert(0, "example_id", pairs["example_id"].to_numpy())
    feats.to_parquet(ART_DIR / "lexical_features.parquet", index=False)


if __name__ == "__main__":
    main()
