from fastapi.testclient import TestClient

from prodsearch.ranker import Ranker
from prodsearch.serve import create_app


def products(catalog, n=6):
    return catalog.head(n)[["product_id", "title", "brand", "color", "bullets"]].to_dict("records")


def test_ranker_ltr_mode_returns_all_products_sorted(artifacts, catalog):
    r = Ranker(art_dir=artifacts)
    assert r.mode == "ltr"
    out = r.rank("blue running shoes", "us", products(catalog))
    assert len(out) == 6
    scores = [x["score"] for x in out]
    assert scores == sorted(scores, reverse=True)
    assert {x["predicted_label"] for x in out} <= {"E", "S", "C", "I"}


def test_ranker_neural_mode(artifacts, catalog):
    r = Ranker(art_dir=artifacts, use_ltr=False)
    assert r.mode == "neural"
    assert len(r.rank("イヤホン", "jp", products(catalog, 3))) == 3


def test_api_rank_health_metrics_and_log(artifacts, catalog, tmp_path):
    log = tmp_path / "log.jsonl"
    with TestClient(create_app(Ranker(art_dir=artifacts), log_path=log)) as client:
        assert client.get("/health").json() == {"status": "ok", "mode": "ltr"}
        resp = client.post("/rank", json={"query": "funda iphone 13", "locale": "es", "products": products(catalog)})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 6 and body["latency_ms"] > 0
        metrics = client.get("/metrics").text
        assert 'rank_requests_total{locale="es"} 1' in metrics
        assert 'rank_latency_ms_bucket{le="+Inf"} 1' in metrics
    assert log.read_text().count("\n") == 1


def test_api_validates_input(artifacts, catalog):
    with TestClient(create_app(Ranker(art_dir=artifacts))) as client:
        assert client.post("/rank", json={"query": "x", "locale": "fr", "products": products(catalog)}).status_code == 422
        assert client.post("/rank", json={"query": "", "locale": "us", "products": products(catalog)}).status_code == 422
        assert client.post("/rank", json={"query": "x", "locale": "us", "products": []}).status_code == 422


def test_fast_ranker_matches_dataframe_pipeline(artifacts, catalog):
    """The numpy/cached online path must give the same scores as the batch feature pipeline."""
    import numpy as np
    import pandas as pd
    import torch

    from prodsearch.lexical import LexicalScorer, add_listwise
    from prodsearch.ltr import feature_sets
    from prodsearch.text import product_text

    r = Ranker(art_dir=artifacts)
    df = catalog.copy()
    query, n = "wireless headphones black", len(df)
    fast = r.score(query, "us", df)["score"]
    fast_again = r.score(query, "us", df)["score"]  # served from the product cache

    m = r.model
    with torch.no_grad():
        qi, qo = r.hasher.encode_many([query])
        pi, po = r.hasher.encode_many([product_text(a, b, c) for a, b, c in zip(df["title"], df["brand"], df["color"])])
        cos, logits = m.interact(m.encode_query(torch.from_numpy(qi), torch.from_numpy(qo)).expand(n, -1),
                                 m.encode_product(torch.from_numpy(pi), torch.from_numpy(po)))
    probs = logits.softmax(-1).numpy()
    f = pd.DataFrame({"nn_cos": cos.numpy(), "p_I": probs[:, 0], "p_C": probs[:, 1], "p_S": probs[:, 2],
                      "p_E": probs[:, 3], "nn_gain": probs @ np.asarray([0.0, 0.01, 0.1, 1.0])})
    lex = LexicalScorer.load(artifacts / "lexical_stats_us.npz", "us").features(
        [query], np.zeros(n, dtype=int), df, np.arange(n))
    for k, v in lex.items():
        f[k] = v
    for loc in ("us", "es", "jp"):
        f[f"is_{loc}"] = float(loc == "us")
    f["query_id"] = 0
    f = add_listwise(f, ["bm25_all", "bm25_title", "nn_cos", "nn_gain"])
    slow = r.booster.predict(f[feature_sets()["ltr_full"]])
    np.testing.assert_allclose(fast, slow, atol=1e-6)
    np.testing.assert_allclose(fast_again, fast)
