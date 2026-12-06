"""Paths and constants shared by every stage of the pipeline."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PRODSEARCH_ROOT", Path(__file__).resolve().parents[2]))
RAW_DIR = ROOT / "data" / "raw"
ART_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
ASSET_DIR = ROOT / "assets"

EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"
SOURCES_FILE = "shopping_queries_dataset_sources.csv"

# ESCI labels as relevance grades (higher is more relevant).
LABEL_TO_GRADE = {"I": 0, "C": 1, "S": 2, "E": 3}
GRADE_TO_LABEL = {v: k for k, v in LABEL_TO_GRADE.items()}
# Gains used for nDCG in the KDD Cup 2022 ESCI Task 1 (Exact 1.0, Substitute 0.1,
# Complement 0.01, Irrelevant 0.0), indexed by grade.
GRADE_GAINS = (0.0, 0.01, 0.1, 1.0)

LOCALES = ("us", "es", "jp")
SEED = 13
