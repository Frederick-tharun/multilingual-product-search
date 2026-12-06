"""Offline evaluation on the official ESCI test split.

Compares every ranker on nDCG (ESCI gains) and MRR of the first Exact product, overall,
per marketplace and per query type, and runs paired bootstrap tests between rankers
(the offline version of an A/B test). Also reports 4-way ESCI classification quality.

Run: ``python -m prodsearch.evaluate``  ->  reports/results.json, reports/results.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import ART_DIR, REPORT_DIR
from .metrics import classification_report, paired_bootstrap, per_query_mrr_exact, per_query_ndcg

SYSTEMS = {
    "random": "Random order",
    "bm25_all": "BM25 (title, brand, colour, bullets)",
    "nn_cos": "Two-tower embedding cosine (neural)",
    "nn_gain": "Neural interaction head (expected gain)",
    "ltr_lexical": "LambdaMART, lexical features only",
    "ltr_full": "LambdaMART, lexical + neural features",
}

COMPARISONS = [
    ("bm25_all", "nn_gain"),
    ("bm25_all", "ltr_lexical"),
    ("ltr_lexical", "ltr_full"),
    ("bm25_all", "ltr_full"),
]


def load_test(tag: str = "multilingual") -> pd.DataFrame:
    pairs = pd.read_parquet(ART_DIR / "pairs.parquet")
    test = pairs[pairs["split"] == "test"]
    lex = pd.read_parquet(ART_DIR / "lexical_features.parquet", columns=["example_id", "bm25_all"])
    nn = pd.read_parquet(ART_DIR / f"neural_scores_{tag}.parquet")
    ltr = pd.read_parquet(ART_DIR / "ltr_scores.parquet")
    df = test.merge(lex, on="example_id").merge(nn, on="example_id").merge(ltr, on="example_id")
    df["random"] = 0.0
    return df


def summarize(df: pd.DataFrame, systems: list[str]) -> dict:
    res: dict = {"overall": {}, "by_locale": {}, "by_source": {}}
    per_q = {}
    for s in systems:
        nd = per_query_ndcg(df, s)
        per_q[s] = nd
        res["overall"][s] = {"ndcg": round(nd.mean(), 4),
                             "mrr_exact": round(per_query_mrr_exact(df, s).mean(), 4)}
    for loc, part in df.groupby("locale"):
        res["by_locale"][loc] = {s: round(per_query_ndcg(part, s).mean(), 4) for s in systems}
        res["by_locale"][loc]["queries"] = int(part["query_id"].nunique())
    for src, part in df.groupby("source"):
        if part["query_id"].nunique() < 50:
            continue
        res["by_source"][src] = {s: round(per_query_ndcg(part, s).mean(), 4) for s in systems}
        res["by_source"][src]["queries"] = int(part["query_id"].nunique())
    return res, per_q


def to_markdown(res: dict) -> str:
    lines = ["# Results on the ESCI test split (Task 1, reduced version)", ""]
    lines += ["| System | nDCG | MRR (first Exact) |", "|---|---:|---:|"]
    for s, v in res["overall"].items():
        lines.append(f"| {SYSTEMS.get(s, s)} | {v['ndcg']:.4f} | {v['mrr_exact']:.4f} |")
    lines += ["", "## nDCG by marketplace", ""]
    systems = list(res["overall"])
    lines += ["| Locale | Queries | " + " | ".join(systems) + " |",
              "|---|---:|" + "---:|" * len(systems)]
    for loc, v in res["by_locale"].items():
        lines.append(f"| {loc} | {v['queries']:,} | " + " | ".join(f"{v[s]:.4f}" for s in systems) + " |")
    lines += ["", "## nDCG by query type", ""]
    lines += ["| Query type | Queries | " + " | ".join(systems) + " |",
              "|---|---:|" + "---:|" * len(systems)]
    for src, v in res["by_source"].items():
        lines.append(f"| {src} | {v['queries']:,} | " + " | ".join(f"{v[s]:.4f}" for s in systems) + " |")
    lines += ["", "## Paired bootstrap tests (2,000 resamples over queries)", ""]
    lines += ["| A | B | delta nDCG (B - A) | 95% CI | p-value | B wins / losses |",
              "|---|---|---:|---|---:|---:|"]
    for t in res["tests"]:
        lines.append(f"| {t['a']} | {t['b']} | {t['delta']:+.4f} | [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                     f"| {t['p_value']:.4f} | {t['wins']:,} / {t['losses']:,} |")
    c = res["classification"]
    lines += ["", "## ESCI 4-way classification (neural head)", "",
              f"Accuracy {c['accuracy']:.4f}, macro F1 {c['macro_f1']:.4f}. "
              "F1 per class: " + ", ".join(f"{k} {v:.3f}" for k, v in c["f1"].items()) + "."]
    if "multilingual_vs_monolingual" in res:
        lines += ["", "## One multilingual model vs one model per language (neural head nDCG)", "",
                  "| Locale | Monolingual | Multilingual | delta | 95% CI | p-value |", "|---|---:|---:|---:|---|---:|"]
        for loc, v in res["multilingual_vs_monolingual"].items():
            lines.append(f"| {loc} | {v['mono']:.4f} | {v['multi']:.4f} | {v['delta']:+.4f} | "
                         f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_value']:.4f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    df = load_test()
    systems = [s for s in SYSTEMS if s in df.columns]
    res, per_q = summarize(df, systems)
    res["tests"] = []
    for a, b in COMPARISONS:
        t = paired_bootstrap(per_q[a], per_q[b])
        res["tests"].append({"a": a, "b": b, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                for k, v in t.items()}})
    res["classification"] = classification_report(df["grade"].to_numpy(), df["nn_grade"].to_numpy())

    # Multilingual vs per-language models, if the per-language runs exist.
    mono = {}
    for loc in ("us", "es", "jp"):
        path = ART_DIR / f"neural_scores_mono_{loc}.parquet"
        if path.exists():
            m = pd.read_parquet(path, columns=["example_id", "nn_gain"]).rename(columns={"nn_gain": "mono"})
            part = df[df["locale"] == loc].merge(m, on="example_id")
            a, b = per_query_ndcg(part, "mono"), per_query_ndcg(part, "nn_gain")
            t = paired_bootstrap(a, b)
            mono[loc] = {"mono": round(a.mean(), 4), "multi": round(b.mean(), 4),
                         "delta": round(t["delta"], 4), "ci95": [round(x, 4) for x in t["ci95"]],
                         "p_value": round(t["p_value"], 4)}
    if mono:
        res["multilingual_vs_monolingual"] = mono

    res["test_queries"] = int(df["query_id"].nunique())
    res["test_pairs"] = int(len(df))
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (REPORT_DIR / "results.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
