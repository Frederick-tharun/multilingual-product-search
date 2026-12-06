PY ?= python
export PYTHONPATH := src

.PHONY: install data features train train-mono ltr evaluate retrieval bench figures all serve test

install:
	pip install -e ".[dev]"

data:
	bash scripts/download_data.sh
	$(PY) -m prodsearch.data

features:
	$(PY) -m prodsearch.lexical

train:
	$(PY) -m prodsearch.train --epochs 3

train-mono:
	$(PY) -m prodsearch.train --epochs 3 --locales us
	$(PY) -m prodsearch.train --epochs 3 --locales es
	$(PY) -m prodsearch.train --epochs 3 --locales jp

ltr:
	$(PY) -m prodsearch.ltr

evaluate:
	$(PY) -m prodsearch.evaluate

retrieval:
	$(PY) -m prodsearch.retrieval

bench:
	$(PY) -m prodsearch.bench

figures:
	$(PY) scripts/make_figures.py

all: data features train ltr train-mono evaluate retrieval bench figures

serve:
	uvicorn prodsearch.serve:app --host 0.0.0.0 --port 8000

test:
	pytest -q
