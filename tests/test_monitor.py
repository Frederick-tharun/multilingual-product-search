import numpy as np
import pandas as pd

from prodsearch.monitor import categorical_psi, drift_report, psi, status


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.05
    assert psi(ref, rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_handles_constant_reference():
    assert psi(np.ones(100), np.ones(100)) < 1e-6
    assert psi(np.ones(100), np.full(100, 2.0)) > 0.25


def test_categorical_psi_and_report():
    ref = pd.DataFrame({"locale": ["us"] * 60 + ["es"] * 20 + ["jp"] * 20, "query_len": np.arange(100) % 7})
    cur = pd.DataFrame({"locale": ["jp"] * 80 + ["us"] * 20, "query_len": np.arange(100) % 7})
    assert categorical_psi(ref["locale"], ref["locale"]) == 0.0
    rep = drift_report(ref, cur)
    assert rep["locale"]["status"] == "drift"
    assert rep["query_len"]["status"] == "stable"
    assert status(0.15) == "watch"
