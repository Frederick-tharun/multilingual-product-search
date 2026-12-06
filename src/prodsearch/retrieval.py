"""Full-catalogue retrieval: find matching products without a candidate list.

Ranking (Task 1) reorders the ~20 products already shown for a query. Before that, a
search engine has to retrieve candidates from the whole catalogue. This module embeds
every product of a marketplace with the neural product tower, indexes them with FAISS,
and measures how many of a query's Exact products land in the top k, compared with BM25
(title, brand and colour) over the same catalogue and with a hybrid of both.

The catalogue here is every product in the dataset for that locale (for example about
482,000 products for us), not Amazon's full catalogue.

Run: ``python -m prodsearch.retrieval``  ->  reports/retrieval.json
"""
from __future__ import annotations

import argparse
import json
import time

import faiss
import numpy as np
import pandas as pd
import torch

from .config import ART_DIR, REPORT_DIR, SEED
from .lexical import binary, bm25_weights, term_counts
from .model import Ragged, SemanticMatcher
from .train import build_token_cache


@torch.no_grad()
def encode(model: SemanticMatcher, ragged: Ragged, idx: np.ndarray, which: str, batch: int = 8192) -> np.ndarray:
    fn = model.encode_query if which == "query" else model.encode_product
    out = [fn(*ragged.gather(idx[s:s + batch])).numpy() for s in range(0, len(idx), batch)]
    return np.ascontiguousarray(np.concatenate(out).astype(np.float32))


def recall_at(ranked: np.ndarray, relevant: list[set], k: int) -> float:
    return float(np.mean([len(set(r[:k].tolist()) & rel) / len(rel) for r, rel in zip(ranked, relevant)]))


def bm25_topk(q_texts: list[str], doc_texts: list[str], k: int, chunk: int = 32) -> tuple[np.ndarray, float]:
    W = bm25_weights(term_counts(doc_texts)).tocsr()
    Q = binary(term_counts(q_texts)).tocsr()
    out = np.empty((len(q_texts), k), dtype=np.int64)
    t0 = time.perf_counter()
    for s in range(0, len(q_texts), chunk):
        S = (W @ Q[s:s + chunk].T).toarray()  # docs x queries
        top = np.argpartition(-S, k, axis=0)[:k]
        for j in range(S.shape[1]):
            col = top[:, j]
            out[s + j] = col[np.argsort(-S[col, j])]
    return out, (time.perf_counter() - t0) * 1000 / len(q_texts)


def main(tag: str = "multilingual", sample: int = 1000, k: int = 100) -> None:
    faiss.omp_set_num_threads(1)
    torch.set_num_threads(2)
    model = SemanticMatcher.load(ART_DIR / f"model_{tag}.pt")
    prod, qry, pairs = build_token_cache(model.cfg)
    products = pd.read_parquet(ART_DIR / "products.parquet", columns=["pidx", "locale", "title", "brand", "color", "in_small"])
    products = products[products["in_small"]].drop(columns="in_small")
    test = pairs[pairs["split"] == "test"]
    rng = np.random.default_rng(SEED)
    report = {"k": k, "sample_queries_per_locale": sample, "locales": {}}
    for loc in ("us", "es", "jp"):
        t_loc = time.time()
        cat = products[products["locale"] == loc].reset_index(drop=True)
        cat_pidx = cat["pidx"].to_numpy()
        pos = pd.Series(np.arange(len(cat)), index=cat_pidx)
        exact = test[(test["locale"] == loc) & (test["grade"] == 3)].groupby("query_id")["pidx"].apply(
            lambda s: set(pos.loc[s.to_numpy()].tolist()))
        qids = exact.index.to_numpy()
        qids = np.sort(rng.choice(qids, size=min(sample, len(qids)), replace=False))
        relevant = [exact.loc[q] for q in qids]
        q_text = test.drop_duplicates("query_id").set_index("query_id").loc[qids, "query"].tolist()

        P = encode(model, prod, cat_pidx, "product")
        Q = encode(model, qry, qids, "query")

        flat = faiss.IndexFlatIP(P.shape[1])
        flat.add(P)
        t0 = time.perf_counter()
        _, I_flat = flat.search(Q, k)
        flat_ms = (time.perf_counter() - t0) * 1000 / len(Q)

        hnsw = faiss.IndexHNSWFlat(P.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 80
        t0 = time.perf_counter()
        hnsw.add(P)
        build_s = time.perf_counter() - t0
        hnsw.hnsw.efSearch = 128
        t0 = time.perf_counter()
        _, I_hnsw = hnsw.search(Q, k)
        hnsw_ms = (time.perf_counter() - t0) * 1000 / len(Q)
        agree = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(I_flat, I_hnsw)]))

        # BM25 over title, brand and colour (the fields the neural model reads), to fit in 8 GB RAM.
        docs = (cat["title"] + " " + cat["brand"] + " " + cat["color"]).tolist()
        I_bm25, bm25_ms = bm25_topk(q_text, docs, k)

        # Hybrid: interleave the two lists, dropping duplicates, until k products.
        hybrid = []
        for a, b in zip(I_bm25, I_hnsw):
            seen, merged = set(), []
            for x in (v for pair in zip(a, b) for v in pair):
                if x >= 0 and x not in seen:
                    seen.add(x)
                    merged.append(x)
                if len(merged) == k:
                    break
            hybrid.append(np.asarray(merged))

        report["locales"][loc] = {
            "catalogue_products": int(len(cat)),
            "queries": int(len(qids)),
            "recall": {
                name: {f"@{c}": round(recall_at(I, relevant, c), 4) for c in (10, 100)}
                for name, I in (("bm25", I_bm25), ("neural_exact", I_flat), ("neural_hnsw", I_hnsw),
                                ("hybrid_bm25_hnsw", hybrid))
            },
            "latency_ms_per_query_single_thread": {
                "bm25_sparse": round(bm25_ms, 2), "faiss_flat": round(flat_ms, 2), "faiss_hnsw": round(hnsw_ms, 3)},
            "hnsw_build_seconds": round(build_s, 1),
            "hnsw_top100_overlap_with_exact_search": round(agree, 4),
            "index_mb": round(P.nbytes / 2**20, 1),
        }
        print(loc, report["locales"][loc], f"{time.time() - t_loc:.0f}s", flush=True)
        del P, flat, hnsw, I_bm25, hybrid
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "retrieval.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=int, default=1000)
    a = ap.parse_args()
    main(sample=a.sample)
