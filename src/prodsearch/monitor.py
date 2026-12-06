"""Drift monitoring: compare live traffic with the offline reference using PSI.

The Population Stability Index (PSI) compares two distributions over bins fixed on the
reference. Usual reading: below 0.1 stable, 0.1 to 0.25 worth watching, above 0.25 drift.

Run: ``python -m prodsearch.monitor --log artifacts/serving_log.jsonl``
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import ART_DIR, REPORT_DIR

NUMERIC = ["query_len", "n_candidates", "top_score", "top_p_exact"]


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant reference: compare on its observed values
        values = np.unique(np.concatenate([reference, current]))
        r = np.array([(reference == v).mean() for v in values])
        c = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(reference, edges)[0] / len(reference)
        c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def categorical_psi(reference: pd.Series, current: pd.Series, eps: float = 1e-4) -> float:
    cats = sorted(set(reference) | set(current))
    r = reference.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = current.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(value: float) -> str:
    return "stable" if value < 0.1 else ("watch" if value < 0.25 else "drift")


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    out = {}
    for col in NUMERIC:
        if col in reference and col in current:
            v = psi(reference[col].to_numpy(), current[col].to_numpy())
            out[col] = {"psi": round(v, 4), "status": status(v)}
    if "locale" in reference and "locale" in current:
        v = categorical_psi(reference["locale"], current["locale"])
        out["locale"] = {"psi": round(v, 4), "status": status(v)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default=str(ART_DIR / "reference_traffic.jsonl"))
    ap.add_argument("--log", default=str(ART_DIR / "serving_log.jsonl"))
    args = ap.parse_args()
    ref = pd.read_json(args.reference, lines=True)
    cur = pd.read_json(args.log, lines=True)
    rep = drift_report(ref, cur)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "drift.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
