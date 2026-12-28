import pandas as pd
import pytest

from prodsearch.hard_negatives import select_hard_negatives, validation_query_ids


def fixture():
    # query ID, normalised query text, marketplace, product index, grade, split, score
    rows = [
        (1, "PHONE", "us", 10, 3, "train", 4),
        (1, "PHONE", "us", 11, 0, "train", 8),
        (1, "PHONE", "us", 12, 0, "train", 7),
        (1, "PHONE", "us", 13, 1, "train", 9),
        (1, "PHONE", "us", 14, 0, "train", 12),  # conflicts with duplicate query below
        (2, "phone", "us", 14, 2, "train", 5),
        (1, "PHONE", "us", 15, 0, "train", 0),   # not lexically hard
        (3, "camera", "us", 20, 3, "train", 4),
        (3, "camera", "us", 21, 0, "train", 99),
        (4, "ＣＡＭＥＲＡ", "us", 22, 3, "test", 4),  # same normalised query
        (5, "shirt", "us", 30, 3, "ltr", 4),
        (5, "shirt", "us", 31, 0, "ltr", 99),
        (6, "notebook", "us", 40, 3, "train", 4),
        (6, "notebook", "us", 41, 0, "train", 12),
        (7, "unknown", "es", 50, 0, "train", 8),  # no exact-positive pair
        (8, "zapatillas", "es", 60, 3, "train", 2),
        (8, "zapatillas", "es", 61, 0, "train", 6),
        (8, "zapatillas", "es", 62, 0, "train", 6),
        (9, "test query", "jp", 70, 0, "test", 100),
    ]
    df = pd.DataFrame(rows, columns=["query_id", "query", "locale", "pidx", "grade", "split", "bm25_all"])
    df["example_id"] = range(len(df))
    scores = df[["example_id", "bm25_all"]].copy()
    return df.drop(columns="bm25_all"), scores


def test_selects_labeled_negatives_without_held_out_or_positive_conflicts():
    pairs, scores = fixture()
    found = select_hard_negatives(pairs, scores, validation_ids={6}, max_per_query=2)
    assert found["query_id"].tolist() == [1, 1, 8, 8]
    assert found["pidx"].tolist() == [11, 12, 61, 62]
    assert found["grade"].eq(0).all()
    assert found["hard_rank"].tolist() == [1, 2, 1, 2]


def test_top_one_and_marketplace_filter_are_deterministic():
    pairs, scores = fixture()
    found = select_hard_negatives(pairs, scores.sample(frac=1, random_state=10),
                                  validation_ids={6}, max_per_query=1, locales=["es"])
    assert found["pidx"].tolist() == [61]


def test_rejects_missing_candidate_score_and_duplicate_ids():
    pairs, scores = fixture()
    with pytest.raises(ValueError, match="finite BM25"):
        select_hard_negatives(pairs, scores[scores["example_id"] != 1], validation_ids={6})
    with pytest.raises(ValueError, match="unique"):
        select_hard_negatives(pairs, pd.concat([scores, scores.iloc[:1]]))
    with pytest.raises(ValueError, match="positive"):
        select_hard_negatives(pairs, scores, max_per_query=0)


def test_validation_query_split_is_reproducible_and_train_only():
    pairs, _ = fixture()
    a = validation_query_ids(pairs, 42)
    assert a == validation_query_ids(pairs, 42)
    assert a <= set(pairs.loc[pairs["split"] == "train", "query_id"])
    assert a.isdisjoint(pairs.loc[pairs["split"] != "train", "query_id"])
