#!/usr/bin/env bash
# Download Amazon's Shopping Queries Dataset (ESCI) from github.com/amazon-science/esci-data
# (Apache 2.0). About 1.2 GB in total, stored with Git LFS.
set -euo pipefail
DEST="${1:-data/raw}"
BASE="https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset"
RAW="https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset"
mkdir -p "$DEST"
for f in shopping_queries_dataset_examples.parquet shopping_queries_dataset_products.parquet; do
  if [ ! -s "$DEST/$f" ]; then
    echo "downloading $f"
    curl -fL --retry 3 -o "$DEST/$f" "$BASE/$f"
  fi
done
curl -fsL -o "$DEST/shopping_queries_dataset_sources.csv" "$RAW/shopping_queries_dataset_sources.csv"
ls -lh "$DEST"
