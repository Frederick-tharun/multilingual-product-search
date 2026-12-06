"""Online ranker: scores one query against its candidate products.

Combines the lexical scorer (BM25 with the marketplace's catalogue statistics), the neural
matcher and the LambdaMART model, with the same features as offline evaluation, so the
served ranking matches the evaluated one (``tests/test_serve.py`` checks this).

Everything that depends only on a product (its embedding and its hashed term counts) is
cached per product, the way a search service precomputes catalogue-side work. Only the
query side and the pairwise features are computed per request.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import rankdata

from .config import ART_DIR, GRADE_GAINS, GRADE_TO_LABEL, LOCALES
from .lexical import FIELDS, LexicalScorer
from .ltr import feature_sets
from .model import SemanticMatcher
from .text import FeatureHasher, product_text

PRODUCT_FIELDS = ("title", "brand", "color", "bullets")
LISTWISE_COLS = ("bm25_all", "bm25_title", "nn_cos", "nn_gain")


def listwise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank, gap to best and z-score within one candidate list (same as ``add_listwise``)."""
    rank = rankdata(-x, method="average").astype(np.float32)
    gap = (x - x.max()).astype(np.float32)
    std = x.std(ddof=1) if len(x) > 1 else 0.0
    z = ((x - x.mean()) / (std if std > 0 else 1.0)).astype(np.float32)
    return rank, gap, z


class Ranker:
    def __init__(self, art_dir: Path = ART_DIR, tag: str = "multilingual", use_ltr: bool = True,
                 threads: int = 1, cache_size: int = 200_000):
        torch.set_num_threads(threads)
        self.model = SemanticMatcher.load(art_dir / f"model_{tag}.pt")
        cfg = self.model.cfg
        self.hasher = FeatureHasher(cfg.n_buckets, cfg.max_features)
        self.scorers = {loc: LexicalScorer.load(art_dir / f"lexical_stats_{loc}.npz", loc)
                        for loc in LOCALES if (art_dir / f"lexical_stats_{loc}.npz").exists()}
        ltr_path = art_dir / "ltr_full.txt"
        self.booster = lgb.Booster(model_file=str(ltr_path)) if use_ltr and ltr_path.exists() else None
        self.features = feature_sets()["ltr_full"]
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self._gains = np.asarray(GRADE_GAINS)

    @property
    def mode(self) -> str:
        return "ltr" if self.booster is not None else "neural"

    def clear_cache(self) -> None:
        self._cache.clear()

    @torch.no_grad()
    def _product_side(self, locale: str, df: pd.DataFrame) -> tuple[torch.Tensor, dict[str, sp.csr_matrix]]:
        keys = [(locale, pid, hash((t, b, c, u))) for pid, t, b, c, u in
                zip(df["product_id"], df["title"], df["brand"], df["color"], df["bullets"])]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            sub = df.iloc[missing]
            texts = [product_text(t, b, c) for t, b, c in zip(sub["title"], sub["brand"], sub["color"])]
            pi, po = self.hasher.encode_many(texts)
            vecs = self.model.encode_product(torch.from_numpy(pi), torch.from_numpy(po))
            counts = LexicalScorer.product_counts(sub)
            for j, i in enumerate(missing):
                self._cache[keys[i]] = (vecs[j], {f: counts[f][j] for f in FIELDS})
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        entries = [self._cache[k] for k in keys]
        P = torch.stack([e[0] for e in entries])
        counts = {f: sp.vstack([e[1][f] for e in entries], format="csr") for f in FIELDS}
        return P, counts

    @torch.no_grad()
    def score(self, query: str, locale: str, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """All features and the final score for each candidate in ``df``."""
        n = len(df)
        P, counts = self._product_side(locale, df)
        qi, qo = self.hasher.encode_many([query])
        q = self.model.encode_query(torch.from_numpy(qi), torch.from_numpy(qo))
        cos, logits = self.model.interact(q.expand(n, -1), P)
        probs = logits.softmax(-1).numpy().astype(np.float64)
        f: dict[str, np.ndarray] = {"nn_cos": cos.numpy().astype(np.float64)}
        for g, name in enumerate(["p_I", "p_C", "p_S", "p_E"]):
            f[name] = probs[:, g]
        f["nn_gain"] = probs @ self._gains
        f["nn_grade"] = probs.argmax(1)
        if self.booster is None or locale not in self.scorers:
            f["score"] = f["nn_gain"]
            return f
        lex = self.scorers[locale].features([query], np.zeros(n, dtype=np.int64), df, np.arange(n), counts=counts)
        f.update(lex)
        for loc in LOCALES:
            f[f"is_{loc}"] = np.full(n, float(loc == locale))
        for c in LISTWISE_COLS:
            f[f"{c}_rank"], f[f"{c}_gap"], f[f"{c}_z"] = listwise(np.asarray(f[c], dtype=np.float64))
        f["list_size"] = np.full(n, float(n))
        X = np.column_stack([np.asarray(f[name], dtype=np.float64) for name in self.features])
        f["score"] = self.booster.predict(X)
        return f

    def rank(self, query: str, locale: str, products: list[dict]) -> list[dict]:
        if locale not in LOCALES:
            raise ValueError(f"unsupported locale {locale!r}")
        df = pd.DataFrame(products)
        for col in PRODUCT_FIELDS:
            df[col] = df[col].fillna("").astype(str) if col in df else ""
        f = self.score(query, locale, df)
        score = f["score"]
        order = np.argsort(-score, kind="stable")
        return [{
            "product_id": str(df["product_id"].iloc[i]),
            "score": round(float(score[i]), 6),
            "predicted_label": GRADE_TO_LABEL[int(f["nn_grade"][i])],
            "p_exact": round(float(f["p_E"][i]), 4),
        } for i in order]
