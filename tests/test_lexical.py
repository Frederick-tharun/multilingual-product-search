import numpy as np
import pandas as pd

from prodsearch.lexical import FEATURE_NAMES, LexicalScorer, add_listwise, bm25_scores


def test_bm25_prefers_matching_and_rarer_terms():
    docs = ["red shoes", "blue shoes", "red red red hat", "garden hose"]
    q = ["red shoes"]
    s = bm25_scores(q, docs, np.zeros(4, dtype=int), np.arange(4))
    assert s[0] == s.max()  # both terms match
    assert s[3] == 0.0  # no term matches
    assert s[1] > 0 and s[2] > 0


def test_scorer_features_and_roundtrip(tmp_path, catalog):
    sc = LexicalScorer("us").fit(catalog)
    qi = np.zeros(len(catalog), dtype=int)
    feats = sc.features(["blue running shoes"], qi, catalog, np.arange(len(catalog)))
    assert set(feats) == set(FEATURE_NAMES)
    best = int(np.argmax(feats["bm25_all"]))
    assert catalog["title"].iloc[best] == "kids running shoes blue"
    assert feats["color_in_query"][best] == 1.0

    sc.save(tmp_path / "s.npz")
    again = LexicalScorer.load(tmp_path / "s.npz", "us").features(["blue running shoes"], qi, catalog,
                                                                  np.arange(len(catalog)))
    np.testing.assert_allclose(again["bm25_all"], feats["bm25_all"])


def test_negation_and_number_features(catalog):
    sc = LexicalScorer("us").fit(catalog)
    n = len(catalog)
    f = sc.features(["bread without gluten", "usb c cable 2 pack"], np.array([0] * n + [1] * n),
                    pd.concat([catalog, catalog]), np.concatenate([np.arange(n), np.arange(n)]))
    assert f["query_has_negation"][:n].max() == 1.0
    cable = n + int(np.flatnonzero(catalog["title"].str.contains("usb c"))[0])
    assert f["number_match"][cable] == 1.0
    assert f["number_match"][0] == -1.0  # query without numbers


def test_add_listwise_ranks_within_query():
    df = pd.DataFrame({"query_id": [1, 1, 2, 2], "x": [0.1, 0.9, 5.0, 1.0]})
    out = add_listwise(df, ["x"])
    assert out["x_rank"].tolist() == [2.0, 1.0, 1.0, 2.0]
    assert out["x_gap"].tolist()[1] == 0.0


def test_fast_query_counts_match_vectorizer():
    from prodsearch.lexical import counts_from_tokens, term_counts
    from prodsearch.text import tokenize

    qs = ["gluten free bread 2 pack", "ワイヤレスイヤホン iPhone用", "zapatillas niño sin cordones", "a a b"]
    assert (term_counts(qs) != counts_from_tokens([tokenize(q) for q in qs])).nnz == 0
