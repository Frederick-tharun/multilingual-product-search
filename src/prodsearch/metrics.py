"""Ranking metrics and paired bootstrap tests (offline A/B comparison of two rankers)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GRADE_GAINS


def _tie_break(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n)


def per_query_ndcg(df: pd.DataFrame, score_col: str, grade_col: str = "grade", k: int | None = None,
                   seed: int = 0) -> pd.Series:
    """nDCG per query with the ESCI gains (E 1.0, S 0.1, C 0.01, I 0.0).

    Ties in the score are broken at random (fixed seed), never by row order, so a model
    that outputs constant scores gets a random ranking rather than the dataset's order.
    Queries whose ideal DCG is 0 are dropped.
    """
    gains = np.asarray(GRADE_GAINS)[df[grade_col].to_numpy()]
    d = pd.DataFrame({
        "q": df["query_id"].to_numpy(),
        "s": df[score_col].to_numpy(dtype=float),
        "g": gains,
        "t": _tie_break(len(df), seed),
    })
    d = d.sort_values(["q", "s", "t"], ascending=[True, False, True], kind="mergesort")
    d["rank"] = d.groupby("q").cumcount()
    disc = 1.0 / np.log2(d["rank"].to_numpy() + 2.0)
    if k is not None:
        disc = np.where(d["rank"].to_numpy() < k, disc, 0.0)
    d["dcg"] = d["g"].to_numpy() * disc
    dcg = d.groupby("q")["dcg"].sum()

    ideal = d.sort_values(["q", "g"], ascending=[True, False], kind="mergesort")
    ideal_rank = ideal.groupby("q").cumcount().to_numpy()
    idisc = 1.0 / np.log2(ideal_rank + 2.0)
    if k is not None:
        idisc = np.where(ideal_rank < k, idisc, 0.0)
    idcg = pd.Series(ideal["g"].to_numpy() * idisc, index=ideal["q"].to_numpy()).groupby(level=0).sum()
    out = (dcg / idcg).replace([np.inf, -np.inf], np.nan).dropna()
    return out[idcg.reindex(out.index) > 0]


def per_query_mrr_exact(df: pd.DataFrame, score_col: str, grade_col: str = "grade", seed: int = 0) -> pd.Series:
    """Reciprocal rank of the first Exact product per query."""
    d = pd.DataFrame({"q": df["query_id"].to_numpy(), "s": df[score_col].to_numpy(dtype=float),
                      "e": df[grade_col].to_numpy() == 3, "t": _tie_break(len(df), seed)})
    d = d.sort_values(["q", "s", "t"], ascending=[True, False, True], kind="mergesort")
    d["rank"] = d.groupby("q").cumcount() + 1
    first = d[d["e"]].groupby("q")["rank"].min()
    return 1.0 / first


def paired_bootstrap(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over queries for the mean difference b - a.

    Returns the observed difference, a 95% confidence interval and a one-sided p-value for
    "b is not better than a". This is the offline analogue of an A/B test readout.
    """
    idx = a.index.intersection(b.index)
    diff = (b.loc[idx] - a.loc[idx]).to_numpy()
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = diff[rng.integers(0, n, n)].mean()
    return {
        "delta": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "p_value": float((boots <= 0).mean()),
        "queries": int(n),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> dict:
    """Accuracy and per-class F1 for the 4-way ESCI classification (Task 2)."""
    from .config import GRADE_TO_LABEL

    out = {"accuracy": float((y_true == y_pred).mean())}
    f1s = {}
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s[GRADE_TO_LABEL[c]] = float(2 * p * r / (p + r)) if p + r else 0.0
    out["f1"] = f1s
    out["macro_f1"] = float(np.mean(list(f1s.values())))
    return out
