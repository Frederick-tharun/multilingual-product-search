import numpy as np
import pandas as pd
import pytest

from prodsearch.metrics import classification_report, paired_bootstrap, per_query_mrr_exact, per_query_ndcg


def frame(grades, scores, qid=1):
    return pd.DataFrame({"query_id": qid, "grade": grades, "s": scores})


def test_perfect_ranking_scores_one():
    df = frame([3, 2, 1, 0], [4.0, 3.0, 2.0, 1.0])
    assert per_query_ndcg(df, "s").iloc[0] == pytest.approx(1.0)


def test_known_value_with_esci_gains():
    # Irrelevant first, then Exact: DCG = 0 + 1/log2(3); ideal DCG = 1.
    df = frame([0, 3], [2.0, 1.0])
    assert per_query_ndcg(df, "s").iloc[0] == pytest.approx(1 / np.log2(3))


def test_ties_are_broken_randomly_not_by_row_order():
    # Rows sorted best-first: a constant scorer must not get credit for that order.
    rows = pd.concat([frame([3] * 2 + [0] * 18, [0.0] * 20, qid=q) for q in range(300)])
    assert per_query_ndcg(rows, "s").mean() < 0.9


def test_queries_without_gain_are_dropped():
    df = pd.concat([frame([0, 0], [1.0, 0.0], qid=1), frame([3, 0], [1.0, 0.0], qid=2)])
    out = per_query_ndcg(df, "s")
    assert out.index.tolist() == [2]


def test_ndcg_at_k_ignores_lower_positions():
    df = frame([0, 0, 3], [3.0, 2.0, 1.0])
    assert per_query_ndcg(df, "s", k=2).iloc[0] == 0.0


def test_mrr_first_exact():
    df = frame([0, 3, 3], [3.0, 2.0, 1.0])
    assert per_query_mrr_exact(df, "s").iloc[0] == pytest.approx(0.5)


def test_paired_bootstrap_detects_clear_improvement():
    a = pd.Series(np.full(500, 0.5))
    b = pd.Series(np.full(500, 0.5) + np.random.default_rng(0).normal(0.05, 0.02, 500))
    res = paired_bootstrap(a, b, n_boot=500)
    assert res["delta"] > 0 and res["ci95"][0] > 0 and res["p_value"] < 0.01


def test_classification_report():
    rep = classification_report(np.array([3, 3, 0, 2]), np.array([3, 0, 0, 2]))
    assert rep["accuracy"] == 0.75
    assert rep["f1"]["E"] == pytest.approx(2 / 3)
