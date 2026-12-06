"""Latency and model-size benchmarks for serving, single CPU thread.

A typical request ranks the ~20 products shown for one query. Paths compared:

* naive:     hash the query and every candidate, run the full model (fp32 PyTorch)
* cached:    product embeddings precomputed offline (they only change when the catalogue
             does); online work is the query tower plus the interaction head
* cached_int8: as cached, with dynamic int8 quantisation of the Linear layers
* cached_onnx: as cached, with the query tower and head exported to ONNX Runtime
* full_ltr_pandas:  first version of the production path: lexical features, neural model
             and LambdaMART, with per-query features built in a pandas DataFrame
* full_ltr_cold / full_ltr_warm: the optimised ``Ranker`` (numpy features, product-side
             work cached per product), with an empty cache and with the products cached

Also checks that the optimised variants keep ranking quality (nDCG on the test split),
and that an fp16 embedding table halves memory without hurting quality.

Run: ``python -m prodsearch.bench``  ->  reports/bench.json, artifacts/reference_traffic.jsonl
"""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

from .config import ART_DIR, REPORT_DIR, SEED
from .metrics import per_query_ndcg
from .model import SemanticMatcher
from .lexical import add_listwise
from .ltr import feature_sets
from .ranker import Ranker
from .text import FeatureHasher, product_text, tokenize
from .train import build_token_cache, score_pairs


class QueryHead(nn.Module):
    """Query tower + interaction head on a pooled query vector and cached product vectors."""

    def __init__(self, m: SemanticMatcher):
        super().__init__()
        self.tower, self.head, self.gains = m.query_tower, m.head, m.gains

    def forward(self, q_pooled: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        q = self.tower(q_pooled).expand(p.shape[0], -1)
        logits = self.head(torch.cat([q, p, q * p, (q - p).abs()], dim=-1))
        return logits.softmax(-1) @ self.gains


def pct(xs: list[float]) -> dict:
    a = np.asarray(xs)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "mean": round(float(a.mean()), 3)}


def main(tag: str = "multilingual", n_requests: int = 1000) -> None:
    torch.set_num_threads(1)
    model = SemanticMatcher.load(ART_DIR / f"model_{tag}.pt")
    hasher = FeatureHasher(model.cfg.n_buckets, model.cfg.max_features)
    prod_cache, qry_cache, pairs = build_token_cache(model.cfg)
    products = pd.read_parquet(ART_DIR / "products.parquet")
    test = pairs[pairs["split"] == "test"]
    rng = np.random.default_rng(SEED)
    qids = rng.choice(test["query_id"].unique(), size=n_requests, replace=False)
    groups = {q: g for q, g in test[test["query_id"].isin(qids)].groupby("query_id")}
    requests = []
    for q in qids:
        g = groups[q]
        p = products.loc[g["pidx"].to_numpy()]
        requests.append({"query": g["query"].iloc[0], "locale": g["locale"].iloc[0],
                         "pidx": g["pidx"].to_numpy(), "products": p})
    report: dict = {"requests": n_requests,
                    "mean_candidates": round(float(np.mean([len(r["pidx"]) for r in requests])), 1)}

    # Offline: product vectors for every product in the test split.
    with torch.no_grad():
        all_p = np.unique(test["pidx"].to_numpy())
        vecs = []
        for s in range(0, len(all_p), 8192):
            vecs.append(model.encode_product(*prod_cache.gather(all_p[s:s + 8192])))
        P = torch.cat(vecs)
    row = pd.Series(np.arange(len(all_p)), index=all_p)

    def run(fn) -> list[float]:
        for r in requests[:20]:
            fn(r)  # warm-up
        times = []
        for r in requests:
            t0 = time.perf_counter()
            fn(r)
            times.append((time.perf_counter() - t0) * 1000)
        return times

    @torch.no_grad()
    def naive(r):
        qi, qo = hasher.encode_many([r["query"]])
        p = r["products"]
        pi, po = hasher.encode_many([product_text(a, b, c) for a, b, c in zip(p["title"], p["brand"], p["color"])])
        q = model.encode_query(torch.from_numpy(qi), torch.from_numpy(qo))
        pv = model.encode_product(torch.from_numpy(pi), torch.from_numpy(po))
        return model.expected_gain(model.interact(q.expand(len(pv), -1), pv)[1])

    head = QueryHead(model).eval()
    head_int8 = torch.ao.quantization.quantize_dynamic(copy.deepcopy(head), {nn.Linear}, dtype=torch.qint8)

    def cached_with(h):
        @torch.no_grad()
        def fn(r):
            qi, qo = hasher.encode_many([r["query"]])
            pooled = model.emb(torch.from_numpy(qi), torch.from_numpy(qo))
            return h(pooled, P[row.loc[r["pidx"]].to_numpy()])
        return fn

    onnx_path = ART_DIR / "query_head.onnx"
    torch.onnx.export(head, (torch.zeros(1, model.cfg.dim), torch.zeros(20, model.cfg.dim)), str(onnx_path),
                      input_names=["q_pooled", "p"], output_names=["gain"],
                      dynamic_axes={"p": {0: "n"}, "gain": {0: "n"}}, opset_version=17, dynamo=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    emb16 = model.emb.weight.detach().numpy().astype(np.float16)
    P_np = P.numpy()

    def cached_onnx(r):
        ids = np.asarray(hasher.ids(r["query"]))
        pooled = emb16[ids].astype(np.float32).mean(0, keepdims=True)
        return sess.run(None, {"q_pooled": pooled, "p": P_np[row.loc[r["pidx"]].to_numpy()]})[0]

    def hash_only(r):
        hasher.encode_many([r["query"]])

    ranker = Ranker(tag=tag, threads=1)
    reference = []

    features = feature_sets()["ltr_full"]

    def full_pandas(r):
        """First version: everything recomputed per request, features in a DataFrame."""
        df = r["products"][["product_id", "title", "brand", "color", "bullets"]].reset_index(drop=True)
        n = len(df)
        with torch.no_grad():
            qi, qo = hasher.encode_many([r["query"]])
            pi, po = hasher.encode_many([product_text(a, b, c) for a, b, c in zip(df["title"], df["brand"], df["color"])])
            cos, logits = model.interact(
                model.encode_query(torch.from_numpy(qi), torch.from_numpy(qo)).expand(n, -1),
                model.encode_product(torch.from_numpy(pi), torch.from_numpy(po)))
        probs = logits.softmax(-1).numpy()
        f = pd.DataFrame({"nn_cos": cos.numpy(), "p_I": probs[:, 0], "p_C": probs[:, 1], "p_S": probs[:, 2],
                          "p_E": probs[:, 3], "nn_gain": probs @ np.asarray([0.0, 0.01, 0.1, 1.0])})
        for k, v in ranker.scorers[r["locale"]].features([r["query"]], np.zeros(n, dtype=np.int64), df,
                                                         np.arange(n)).items():
            f[k] = v
        for loc in ("us", "es", "jp"):
            f[f"is_{loc}"] = float(loc == r["locale"])
        f["query_id"] = 0
        f = add_listwise(f, ["bm25_all", "bm25_title", "nn_cos", "nn_gain"])
        return ranker.booster.predict(f[features])

    def full_cold(r):
        ranker.clear_cache()
        return ranker.rank(r["query"], r["locale"], r["products"].to_dict("records"))

    def full_warm(r):
        return ranker.rank(r["query"], r["locale"], r["products"].to_dict("records"))

    lat = {
        "naive_fp32": pct(run(naive)),
        "cached_fp32": pct(run(cached_with(head))),
        "cached_int8": pct(run(cached_with(head_int8))),
        "cached_onnx_fp16_table": pct(run(cached_onnx)),
        "query_hashing_only": pct(run(hash_only)),
    }
    lat["full_ltr_pandas"] = pct(run(full_pandas))
    lat["full_ltr_cold"] = pct(run(full_cold))
    for r in requests:  # prime the product cache, as a running service would be
        full_warm(r)
    full_times = run(full_warm)
    lat["full_ltr_warm"] = pct(full_times)
    report["latency_ms_per_request"] = lat
    # The optimised ranker must produce the same ranking as the first version.
    same = 0
    for r in requests[:200]:
        df = r["products"][["product_id", "title", "brand", "color", "bullets"]].reset_index(drop=True)
        a = full_pandas(r)
        b = ranker.score(r["query"], r["locale"], df)["score"]
        same += int(np.allclose(a, b, atol=1e-6))
    report["optimised_ranker_matches_first_version"] = f"{same}/200 requests"
    for r, ms in zip(requests, full_times):
        top = ranker.rank(r["query"], r["locale"], r["products"].to_dict("records"))[0]
        reference.append({"locale": r["locale"], "query_len": len(tokenize(r["query"])),
                          "n_candidates": len(r["pidx"]), "top_score": top["score"],
                          "top_p_exact": top["p_exact"], "latency_ms": round(ms, 3)})
    with open(ART_DIR / "reference_traffic.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in reference)

    # Quality of the optimised variants on the full test split.
    with torch.no_grad():
        t = test[["query_id", "grade", "pidx"]].reset_index(drop=True)
        qv = {}
        uq = t["query_id"].unique()
        for s in range(0, len(uq), 4096):
            qv.update(zip(uq[s:s + 4096], model.emb(*qry_cache.gather(uq[s:s + 4096]))))
        pooled = torch.stack([qv[q] for q in t["query_id"].to_numpy()])
        pvec = P[row.loc[t["pidx"].to_numpy()].to_numpy()]
        quality = {}
        for name, h in (("fp32", head), ("int8_dynamic", head_int8)):
            t[name] = torch.cat([h(pooled[s:s + 8192], pvec[s:s + 8192])
                                 for s in range(0, len(t), 8192)]).numpy()
            quality[name] = round(float(per_query_ndcg(t, name).mean()), 4)
        m16 = copy.deepcopy(model)
        m16.emb.weight.data = m16.emb.weight.data.half().float()
        s16 = score_pairs(m16, prod_cache, qry_cache, test)
        t["fp16_table"] = s16["nn_gain"].to_numpy()
        quality["fp16_embedding_table"] = round(float(per_query_ndcg(t, "fp16_table").mean()), 4)
    report["test_ndcg_neural_head"] = quality
    n_emb = model.emb.weight.numel()
    report["model_size_mb"] = {
        "embedding_table_fp32": round(n_emb * 4 / 2**20, 1),
        "embedding_table_fp16": round(n_emb * 2 / 2**20, 1),
        "dense_layers_fp32": round(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("emb.")) * 4 / 2**20, 2),
        "onnx_query_head": round(onnx_path.stat().st_size / 2**20, 2),
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
