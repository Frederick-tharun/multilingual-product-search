"""Mine BM25-hard, explicitly irrelevant candidates for a future retrieval experiment.

Uses only fit-split labels from the reduced ESCI dataset. It never labels an
unjudged product as irrelevant and never writes an existing training artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ART_DIR, SEED
from .text import normalize

OUTPUT_COLUMNS = ["query_id", "locale", "pidx", "example_id", "grade", "bm25_all", "hard_rank"]


def select_hard_negatives(pairs: pd.DataFrame, lexical: pd.DataFrame,
                          validation_ids=(), max_per_query: int = 3,
                          locales: list[str] | None = None) -> pd.DataFrame:
    """Return high-BM25 grade-I products for fit queries with an exact match.

    Exclude held-out query IDs and normalised query text across splits. Also
    exclude conflicting positive labels for the same normalised query and
    product (same marketplace). Scores are joined by stable example ID.
    """
    if max_per_query < 1:
        raise ValueError("max_per_query must be positive")
    required = {"query_id", "query", "locale", "pidx", "example_id", "grade", "split"}
    if not required <= set(pairs) or not {"example_id", "bm25_all"} <= set(lexical):
        raise ValueError("Missing required pair or lexical columns")
    if pairs["example_id"].duplicated().any() or lexical["example_id"].duplicated().any():
        raise ValueError("Example IDs must be unique")
    if not pairs["grade"].isin([0, 1, 2, 3]).all():
        raise ValueError("Invalid ESCI grade")

    work = pairs.assign(query_norm=pairs["query"].map(lambda q: normalize(q).strip()))
    hold = work[(work["split"] != "train") | work["query_id"].isin(validation_ids)]
    fit = work[(work["split"] == "train")
               & ~work["query_id"].isin(hold["query_id"])
               & ~work["query_norm"].isin(hold["query_norm"])
               & work["query_norm"].ne("")]
    keys = ["query_norm", "locale", "pidx"]
    positive = fit[fit["grade"] > 0][keys].drop_duplicates().assign(known_positive=True)
    if locales:
        fit = fit[fit["locale"].isin(locales)]
    groups = ["query_id", "locale"]
    exact_queries = fit[fit["grade"] == 3][groups].drop_duplicates()
    negatives = fit[fit["grade"] == 0].merge(exact_queries, on=groups, how="inner")
    negatives = negatives.merge(positive, on=keys, how="left")
    negatives = negatives[negatives["known_positive"].isna()].drop(columns="known_positive")
    negatives = negatives.merge(lexical[["example_id", "bm25_all"]], on="example_id",
                                how="left", validate="one_to_one")
    if not np.isfinite(negatives["bm25_all"]).all():
        raise ValueError("Candidate is missing a finite BM25 score")
    negatives = negatives[negatives["bm25_all"] > 0].sort_values(
        groups + ["bm25_all", "pidx", "example_id"],
        ascending=[True, True, False, True, True], kind="stable")
    negatives = negatives.drop_duplicates(groups + ["pidx"])
    selected = negatives.groupby(groups, sort=False).head(max_per_query).copy()
    selected["hard_rank"] = selected.groupby(groups, sort=False).cumcount() + 1
    return selected[OUTPUT_COLUMNS].reset_index(drop=True)


def validation_query_ids(pairs: pd.DataFrame, seed: int,
                         locales: list[str] | None = None) -> set[int]:
    """Mirror the existing training script's 5% query-level early-stopping split."""
    train = pairs[pairs["split"] == "train"]
    if locales:
        train = train[train["locale"].isin(locales)]
    query_ids = train["query_id"].unique()
    if len(query_ids) < 2:
        raise ValueError("At least two training queries are required")
    rng = np.random.default_rng(seed)
    return set(rng.choice(query_ids, size=max(1, int(0.05 * len(query_ids))),
                          replace=False).tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--art-dir", type=Path, default=ART_DIR)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--max-per-query", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--locales", nargs="+", choices=["us", "es", "jp"])
    args = ap.parse_args()
    output = args.output or args.art_dir / "hard_negatives.parquet"
    if output.exists():
        ap.error(f"Refusing to overwrite {output}; choose a new output path")
    pairs = pd.read_parquet(args.art_dir / "pairs.parquet")
    lexical = pd.read_parquet(args.art_dir / "lexical_features.parquet",
                              columns=["example_id", "bm25_all"])
    validation = validation_query_ids(pairs, args.seed, args.locales)
    selected = select_hard_negatives(pairs, lexical, validation, args.max_per_query, args.locales)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(output, index=False)
    print(json.dumps({"output": str(output), "seed": args.seed, "max_per_query": args.max_per_query,
                      "validation_queries_excluded": len(validation), "selected_pairs": len(selected),
                      "selected_by_locale": selected.groupby("locale").size().to_dict()}, indent=2))


if __name__ == "__main__":
    main()
