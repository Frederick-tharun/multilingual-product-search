"""Learning-to-rank (LightGBM LambdaMART) over lexical and neural features.

Trained on the ``ltr`` query split, which the neural model never saw, with ESCI gains as
the LambdaMART label gains so the objective matches the evaluation metric.

Run: ``python -m prodsearch.ltr``
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ART_DIR, GRADE_GAINS, REPORT_DIR, SEED
from .lexical import add_listwise

LEXICAL = ["bm25_title", "bm25_brand", "bm25_color", "bm25_bullets", "bm25_all", "overlap_title",
           "overlap_all", "brand_in_query", "color_in_query", "number_match", "query_has_negation",
           "negated_all_present", "query_len", "title_len"]
NEURAL = ["nn_cos", "p_E", "p_S", "p_C", "p_I", "nn_gain"]
LOCALE = ["is_us", "is_es", "is_jp"]


def load_frame(tag: str = "multilingual") -> pd.DataFrame:
    pairs = pd.read_parquet(ART_DIR / "pairs.parquet")
    pairs = pairs[pairs["split"].isin(["ltr", "test"])]
    lex = pd.read_parquet(ART_DIR / "lexical_features.parquet")
    nn = pd.read_parquet(ART_DIR / f"neural_scores_{tag}.parquet")
    df = pairs.merge(lex, on="example_id").merge(nn, on="example_id")
    for loc in ("us", "es", "jp"):
        df[f"is_{loc}"] = (df["locale"] == loc).astype(np.float32)
    df = df.sort_values(["query_id", "example_id"]).reset_index(drop=True)
    return add_listwise(df, ["bm25_all", "bm25_title", "nn_cos", "nn_gain"])


def feature_sets() -> dict[str, list[str]]:
    lw = lambda cols: [f"{c}_{s}" for c in cols for s in ("rank", "gap", "z")]
    lexical = LEXICAL + lw(["bm25_all", "bm25_title"]) + ["list_size"] + LOCALE
    return {"ltr_lexical": lexical, "ltr_full": lexical + NEURAL + lw(["nn_cos", "nn_gain"])}


def fit_ranker(train: pd.DataFrame, features: list[str], seed: int = SEED) -> tuple[lgb.Booster, dict]:
    rng = np.random.default_rng(seed)
    qs = train["query_id"].unique()
    val_q = set(rng.choice(qs, size=int(0.2 * len(qs)), replace=False).tolist())
    is_val = train["query_id"].isin(val_q).to_numpy()

    def ds(mask):
        part = train[mask]
        group = part.groupby("query_id", sort=False).size().to_numpy()
        return lgb.Dataset(part[features], label=part["grade"], group=group, free_raw_data=False)

    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [40],
        "label_gain": list(GRADE_GAINS), "learning_rate": 0.05, "num_leaves": 63,
        "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambdarank_truncation_level": 40, "verbose": -1, "seed": seed,
        "num_threads": 2,
    }
    dtrain, dval = ds(~is_val), ds(is_val)
    booster = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    info = {"best_iteration": booster.best_iteration,
            "val_ndcg": round(booster.best_score["valid_0"]["ndcg@40"], 4)}
    return booster, info


def main(tag: str = "multilingual") -> None:
    t0 = time.time()
    df = load_frame(tag)
    train, test = df[df["split"] == "ltr"], df[df["split"] == "test"]
    out = test[["example_id"]].copy()
    report = {}
    for name, feats in feature_sets().items():
        booster, info = fit_ranker(train, feats)
        out[name] = booster.predict(test[feats], num_iteration=booster.best_iteration)
        imp = pd.Series(booster.feature_importance("gain"), index=feats).sort_values(ascending=False)
        info["top_features_by_gain"] = (imp / imp.sum()).round(4).head(12).to_dict()
        report[name] = info
        booster.save_model(str(ART_DIR / f"{name}.txt"), num_iteration=booster.best_iteration)
        print(name, info, flush=True)
    out.to_parquet(ART_DIR / "ltr_scores.parquet", index=False)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "ltr.json").write_text(json.dumps(report, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
