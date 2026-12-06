"""Prepare Amazon's Shopping Queries (ESCI) dataset for training and evaluation.

Keeps the reduced "small version" used for KDD Cup 2022 Task 1 (query-product ranking):
48,300 queries and about 1.1M labelled query-product pairs in English (us), Spanish (es)
and Japanese (jp). The official test split is kept untouched. The official training
queries are split by query into:

* ``train`` (85%): trains the neural matching model.
* ``ltr`` (15%): trains the learning-to-rank model on top of the neural scores, so the
  ranker never sees scores the neural model was fitted on.

The neural model can also learn from the extra training queries of the large version
(``extra_train.parquet``): queries that are not part of the reduced version at all, and whose
text does not appear among the test or ltr queries, so no evaluation query leaks into training.

Run: ``python -m prodsearch.data``
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import ART_DIR, EXAMPLES_FILE, LABEL_TO_GRADE, PRODUCTS_FILE, RAW_DIR, SEED, SOURCES_FILE

BULLET_CHARS = 1000


def prepare(raw_dir=RAW_DIR, out_dir=ART_DIR, ltr_frac: float = 0.15, seed: int = SEED,
            max_queries: int | None = None) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = pd.read_parquet(
        raw_dir / EXAMPLES_FILE,
        columns=["example_id", "query", "query_id", "product_id", "product_locale",
                 "esci_label", "small_version", "split"],
    )
    ex = ex.rename(columns={"product_locale": "locale"})
    small_q = set(ex.loc[ex["small_version"] == 1, "query_id"])
    extra = ex[(ex["small_version"] == 0) & (ex["split"] == "train") & ~ex["query_id"].isin(small_q)]
    ex = ex[ex["small_version"] == 1].drop(columns="small_version")
    if max_queries:  # for quick experiments and tests
        keep = ex["query_id"].drop_duplicates().sample(max_queries, random_state=seed)
        ex = ex[ex["query_id"].isin(keep)]

    sources = pd.read_csv(raw_dir / SOURCES_FILE)
    ex = ex.merge(sources, on="query_id", how="left")
    ex["source"] = ex["source"].fillna("other")
    ex["grade"] = ex["esci_label"].map(LABEL_TO_GRADE).astype(np.int8)

    # Split official training queries into the neural-model part and the ranker part.
    rng = np.random.default_rng(seed)
    train_q = np.sort(ex.loc[ex["split"] == "train", "query_id"].unique())
    ltr_q = set(rng.choice(train_q, size=int(len(train_q) * ltr_frac), replace=False).tolist())
    ex.loc[(ex["split"] == "train") & ex["query_id"].isin(ltr_q), "split"] = "ltr"

    # Extra training queries: drop any whose normalised text equals a held-out query.
    from .text import normalize
    held_out = {normalize(q) for q in ex.loc[ex["split"] != "train", "query"].unique()}
    extra = extra[~extra["query"].map(normalize).isin(held_out)].drop(columns="small_version")
    if max_queries:
        extra = extra.iloc[:0]
    extra = extra.assign(grade=extra["esci_label"].map(LABEL_TO_GRADE).astype(np.int8), source="extra")

    # Products are keyed by (product_id, locale): the same ASIN can be listed in several shops.
    small_keys = ex[["product_id", "locale"]].drop_duplicates()
    keys = pd.concat([small_keys, extra[["product_id", "locale"]]]).drop_duplicates()
    table = pq.read_table(
        raw_dir / PRODUCTS_FILE,
        columns=["product_id", "product_locale", "product_title", "product_brand",
                 "product_color", "product_bullet_point"],
    )
    prod = table.to_pandas().rename(columns={
        "product_locale": "locale", "product_title": "title", "product_brand": "brand",
        "product_color": "color", "product_bullet_point": "bullets"})
    del table
    prod = prod.merge(keys, on=["product_id", "locale"], how="inner")
    prod["bullets"] = prod["bullets"].fillna("").str.slice(0, BULLET_CHARS)
    for c in ("title", "brand", "color"):
        prod[c] = prod[c].fillna("")
    prod = prod.drop_duplicates(["product_id", "locale"])
    # Products of the reduced version first, so its catalogue is a prefix of the table.
    prod = prod.merge(small_keys.assign(in_small=True), on=["product_id", "locale"], how="left")
    prod["in_small"] = prod["in_small"].fillna(False).astype(bool)
    prod = prod.sort_values("in_small", ascending=False, kind="mergesort").reset_index(drop=True)
    prod["pidx"] = np.arange(len(prod), dtype=np.int64)

    ex = ex.merge(prod[["product_id", "locale", "pidx"]], on=["product_id", "locale"], how="inner")
    ex = ex.sort_values(["query_id", "example_id"]).reset_index(drop=True)

    extra = extra.merge(prod[["product_id", "locale", "pidx"]], on=["product_id", "locale"], how="inner")
    ex.to_parquet(out_dir / "pairs.parquet", index=False)
    extra.to_parquet(out_dir / "extra_train.parquet", index=False)
    prod.to_parquet(out_dir / "products.parquet", index=False)

    stats = {
        "pairs": int(len(ex)),
        "queries": int(ex["query_id"].nunique()),
        "products": int(len(prod)),
        "products_in_reduced_version": int(prod["in_small"].sum()),
        "extra_train": {"pairs": int(len(extra)), "queries": int(extra["query_id"].nunique())},
        "by_split": ex.groupby("split").agg(pairs=("example_id", "size"),
                                            queries=("query_id", "nunique")).to_dict("index"),
        "label_share": ex["esci_label"].value_counts(normalize=True).round(4).to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-queries", type=int, default=None)
    args = ap.parse_args()
    print(prepare(max_queries=args.max_queries))


if __name__ == "__main__":
    main()
