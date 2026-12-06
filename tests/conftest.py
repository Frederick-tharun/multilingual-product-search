"""Tiny synthetic artefacts so the tests run in seconds without downloading the dataset."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from prodsearch.lexical import LexicalScorer
from prodsearch.ltr import feature_sets
from prodsearch.model import ModelConfig, SemanticMatcher

TITLES = [
    "wireless bluetooth headphones over ear", "usb c charging cable 2 pack", "gluten free bread mix",
    "stainless steel water bottle 1 litre", "kids running shoes blue", "phone case for iphone 13",
    "zapatillas de running para hombre", "funda para iphone 13 transparente", "ワイヤレス イヤホン bluetooth",
    "coffee grinder electric", "yoga mat non slip", "led desk lamp dimmable",
]


@pytest.fixture(scope="session")
def catalog() -> pd.DataFrame:
    return pd.DataFrame({
        "product_id": [f"P{i}" for i in range(len(TITLES))],
        "title": TITLES,
        "brand": ["Acme", "Volt", "Bakery", "Hydro", "Run", "Shield", "Corre", "Funda", "Oto", "Grind", "Zen", "Lux"],
        "color": ["black", "white", "", "silver", "blue", "clear", "red", "clear", "white", "", "purple", ""],
        "bullets": ["great product"] * len(TITLES),
    })


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory, catalog):
    """Model, lexical statistics and a LambdaMART file, all tiny, in a temp directory."""
    d = tmp_path_factory.mktemp("artifacts")
    torch_cfg = ModelConfig(n_buckets=2**12, dim=16, hidden=32)
    SemanticMatcher(torch_cfg).save(d / "model_multilingual.pt")
    for loc in ("us", "es", "jp"):
        LexicalScorer(loc).fit(catalog).save(d / f"lexical_stats_{loc}.npz")
    feats = feature_sets()["ltr_full"]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((400, len(feats))), columns=feats)
    y = rng.integers(0, 4, 400)
    ds = lgb.Dataset(X, label=y, group=[20] * 20)
    booster = lgb.train({"objective": "lambdarank", "label_gain": [0, 0.01, 0.1, 1.0], "verbose": -1,
                         "min_data_in_leaf": 5}, ds, num_boost_round=5)
    booster.save_model(str(d / "ltr_full.txt"))
    return d
