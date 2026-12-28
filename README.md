# Multilingual Product Search Ranker

Ranks the products a shopper sees for a search query in English, Spanish and Japanese. Built on Amazon's Shopping Queries (ESCI) dataset, it combines BM25, a PyTorch semantic matching model trained from scratch, and a LightGBM LambdaMART ranker. It also includes offline A/B testing, FAISS catalogue retrieval, latency optimisation and a FastAPI service with drift monitoring.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Tests](https://github.com/Frederick-tharun/multilingual-product-search/actions/workflows/ci.yml/badge.svg)

![nDCG by marketplace](assets/ndcg_by_locale.png)

## The problem

Amazon has written about this problem on its science blog in three places:

- **[The ESCI challenge](https://www.amazon.science/blog/amazon-product-query-competition-draws-more-than-9-200-submissions)** (KDD Cup 2022). Amazon released the Shopping Queries Dataset: about 130,000 difficult real customer queries with 2.6 million human relevance labels. Each product shown for a query is labelled **E**xact, **S**ubstitute, **C**omplement or **I**rrelevant. Many queries were picked because keyword matching handles them badly, for example negations ("gluten-free bread" should not return wheat bread) and queries that need attribute parsing.
- **[Multilingual shopping systems](https://www.amazon.science/blog/multilingual-shopping-systems)** (WSDM 2020). Amazon's stores run in many languages. Training one query-product matching model on several languages at once improved results in every language.
- **[Semantic Product Search](https://arxiv.org/abs/1907.00937)** (Nigam et al., KDD 2019). This model was trained from scratch on hashed word and character n-grams, so misspellings, model numbers and unseen words still get useful embeddings. It used a 3-part hinge loss that separates purchased, shown-but-not-purchased and random products.

This project rebuilds that stack at laptop scale, on CPU. It ranks the roughly 20 candidate products shown for each query (ESCI Task 1) across the US, Spanish and Japanese stores. It also adds the parts a production team needs: a measurable evaluation framework, a latency budget, an API, and monitoring.

## How it works

```mermaid
flowchart LR
    subgraph Offline
        D[ESCI dataset<br/>1.1M labelled pairs, 3 languages] --> S[Splits by query<br/>train / ltr / test]
        S --> NN[Train neural matcher<br/>PyTorch, CPU]
        S --> LX[BM25 statistics<br/>per marketplace]
        NN --> LTR[Train LambdaMART<br/>on held-out ltr split]
        LX --> LTR
        NN --> IDX[Embed catalogue<br/>FAISS HNSW index]
    end
    subgraph Online
        Q[Query + candidates] --> F1[Lexical features<br/>BM25 per field, match flags]
        Q --> F2[Neural features<br/>cosine, P of E/S/C/I]
        F1 --> R[LambdaMART score]
        F2 --> R
        R --> A[FastAPI /rank<br/>metrics + request log]
        A --> M[PSI drift monitor]
    end
```

1. **Data** (`data.py`). Uses the reduced Task 1 version: 48,300 queries and 1.1M pairs. The official test split (14,496 queries) stays untouched. The official training queries are split by query into `train` (neural model) and `ltr` (15%, ranker only), so the ranker never sees scores the neural model was fitted on. The neural model also learns from 65,819 extra training queries from the large version. Any query whose text matches a test or ltr query is removed first, so no evaluation query leaks into training.
2. **Tokenisation** (`text.py`). Text is NFKC-normalised. English and Spanish are split into words. Japanese has no spaces, so kana and kanji runs become character bigrams, while Latin brand names and model numbers stay whole.
3. **Lexical scorer** (`lexical.py`). BM25 for title, brand, colour, bullet points and all fields together, with document frequencies computed per marketplace like an inverted index. It also produces match features: query-term overlap, brand and colour in the query, number match ("64gb", "2 pack") and negation flags.
4. **Neural matcher** (`model.py`, `train.py`). Hashed unigrams, bigrams and character trigrams go into one shared embedding table (2^19 buckets × 128 dimensions) with mean pooling, then into query and product towers. Two outputs come from these towers:
   - **Cosine similarity**, trained with the 3-part hinge loss. Exact products should score above 0.9, other shown products below 0.55, and random in-batch products below 0.2.
   - **An interaction head** on `[q, p, q*p, |q-p|]` (Hadamard product, as in the multilingual paper). It predicts the probability of each of E/S/C/I.

   One model covers all three languages. Token dropout keeps the embedding table from memorising training pairs.
5. **Ranker** (`ltr.py`). LightGBM LambdaMART uses the ESCI gains as label gains, so it optimises the metric it is judged on. Each score is also given as rank, gap to best and z-score within its query, because a product's score only means something next to the other candidates for that query.
6. **Evaluation** (`evaluate.py`, `metrics.py`). nDCG uses the KDD Cup gains (E 1.0, S 0.1, C 0.01, I 0). Ties are broken at random, never by row order. Results are reported by marketplace and by query type. A paired bootstrap over queries gives a 95% confidence interval and p-value for every model comparison, the offline version of an A/B test readout.
7. **Serving** (`ranker.py`, `serve.py`, `monitor.py`, `bench.py`). One `Ranker` class runs the same features and models online as offline. The FastAPI service exposes `/rank`, `/health` and Prometheus `/metrics`, and logs each request. `monitor.py` compares live traffic with a reference using the Population Stability Index.

## Results

All numbers below come from `reports/*.json`, produced by `make all` on 2 CPU cores.

### Ranking: official ESCI test split (14,496 queries, 336,373 query-product pairs)

| Ranker | nDCG | MRR of first Exact |
|---|---:|---:|
| Random order | 0.7512 | 0.6204 |
| BM25 (title, brand, colour, bullets) | 0.8307 | 0.7704 |
| Neural model, embedding cosine | 0.8204 | 0.7486 |
| Neural model, interaction head | 0.8273 | 0.7628 |
| LambdaMART, lexical features | 0.8369 | 0.7831 |
| **LambdaMART, lexical + neural features** | **0.8494** | **0.8067** |

**Offline A/B readout.** Paired bootstrap over queries, 2,000 resamples:

| Change | Δ nDCG | 95% CI | p-value | queries better / worse |
|---|---:|---|---:|---:|
| BM25 → LambdaMART (lexical) | +0.0062 | [+0.0047, +0.0076] | < 0.001 | 7,458 / 6,356 |
| LambdaMART: add neural features | +0.0125 | [+0.0111, +0.0139] | < 0.001 | 7,830 / 6,065 |
| BM25 → full ranker | +0.0187 | [+0.0171, +0.0203] | < 0.001 | 8,248 / 5,739 |
| BM25 → neural head alone | −0.0033 | [−0.0056, −0.0011] | 0.997 | 6,945 / 7,370 |

**By query type** (nDCG):

| Query type | Queries | BM25 | Neural head | Full ranker |
|---|---:|---:|---:|---:|
| Negations ("without", "sin", ...) | 1,763 | 0.7897 | 0.7968 | 0.8085 |
| Attribute parsing | 1,215 | 0.8449 | 0.8325 | 0.8578 |
| Behavioural | 851 | 0.8523 | 0.8383 | 0.8592 |
| Other | 10,637 | 0.8341 | 0.8310 | 0.8545 |

**One multilingual model vs one model per language** (neural head, same training budget):

| Store | Per-language model | Multilingual model | Δ | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| us | 0.8231 | 0.8228 | −0.0004 | [−0.0026, +0.0016] | 0.63 |
| es | 0.8190 | 0.8213 | +0.0023 | [−0.0019, +0.0061] | 0.13 |
| jp | 0.8424 | 0.8451 | +0.0027 | [−0.0007, +0.0059] | 0.054 |

What the results say:

- **The neural model on its own is slightly worse than BM25, but it knows things BM25 does not.** Adding its scores to the ranker is the largest single gain: +0.0125 nDCG and +0.0236 MRR. Its expected-gain z-score is the ranker's second most important feature, with 12% of the total split gain.
- **Negation queries are the hardest type,** with BM25 at only 0.790, and the only type where the neural model alone beats BM25.
- **One model for three languages is as good as three separate models.** No difference is significant at the 5% level. Spanish and Japanese, which have less training data, lean positive, the direction Amazon reported for multilingual training. Serving one embedding table instead of three also cuts memory to a third.
- **Telling Exact from Substitute is hard for a model trained from scratch.** On the 4-way ESCI classification it reaches 0.490 accuracy and 0.359 macro F1 (F1 by class: Exact 0.62, Substitute 0.34, Irrelevant 0.31, Complement 0.17).
- For context, Amazon's blog reports a Task 1 baseline of 0.8503 nDCG and a winning score of 0.9043. Those were measured on the competition's private test set, so they cannot be compared directly with this public test split.

### Catalogue retrieval with FAISS

This experiment uses 1,000 test queries per store. The catalogue is every product of that store in the dataset. Recall@100 is the share of a query's Exact products found in the top 100.

| Store | Products | BM25 | Neural, exact search | Neural, HNSW | Hybrid (BM25 + HNSW) | HNSW ms/query | Exact search ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| us | 482,105 | 0.549 | 0.362 | 0.350 | 0.557 | 0.27 | 1.63 |
| es | 167,761 | 0.553 | 0.306 | 0.288 | 0.540 | 0.19 | 0.72 |
| jp | 233,850 | 0.590 | 0.233 | 0.211 | 0.558 | 0.20 | 0.91 |

The embeddings are a weak first-stage retriever. The model learned to reorder the ~20 products already shown for a query, and its only other negatives were random products, so it never learned to separate an Exact product from the many near-misses in a large catalogue. Hard-negative training is the fix (see below). HNSW is about 4 to 6 times faster than exact search and keeps 87% to 93% of the exact top 100.

### Serving latency and model size

Measured on one CPU thread over 1,000 test requests, averaging 23.3 candidates each:

![Latency](assets/latency.png)

| Path | p50 ms | p95 ms | Notes |
|---|---:|---:|---|
| Full ranker, first version | 24.2 | 37.0 | Features rebuilt per request in a pandas DataFrame |
| Full ranker, optimised, products cached | **8.9** | **13.3** | Same ranking as the first version in 200/200 checked requests |
| Full ranker, optimised, empty cache | 16.9 | 34.0 | First time a product is seen |
| Neural only, full model fp32 | 2.7 | 6.5 | Hashes and encodes every candidate |
| Neural only, cached product vectors | 0.66 | 0.79 | Product embeddings precomputed offline |
| Neural only, cached + ONNX Runtime, fp16 table | 0.38 | 0.59 | No PyTorch needed at serving time |

- **Profiling came before optimising.** In the first version, 28% of the time went to building per-query features in pandas, 24% to lexical features and 18% to the neural model, about half of that hashing product text. The optimised ranker builds features in NumPy and caches everything that depends only on a product: its embedding and its hashed term counts. That makes the warm path 2.7 times faster at p50 and 2.8 times faster at p95, and a test checks that the scores are unchanged.
- **Storing the embedding table in fp16** halves it from 256 MB to 128 MB with identical test nDCG (0.8273). Dynamic int8 quantisation of the dense layers was slower at this model size (0.85 ms vs 0.66 ms) and cost 0.0013 nDCG, so it is not used.


## Quickstart

```bash
git clone https://github.com/Frederick-tharun/multilingual-product-search.git
cd multilingual-product-search
pip install -e ".[dev]"          # Python 3.10+; CPU is enough

make test                        # 34 unit and API tests on synthetic data, no download
make all                         # download ESCI (~1.2 GB), train, evaluate, benchmark (~1 h on 2 CPU cores, 8 GB RAM)
make serve                       # API on http://localhost:8000 (docs at /docs)
```

Rank products for a query:

```bash
curl -s localhost:8000/rank -H 'content-type: application/json' -d '{
  "query": "funda iphone 13 transparente",
  "locale": "es",
  "products": [
    {"product_id": "A", "title": "Funda transparente para iPhone 13, antigolpes", "brand": "Spigen"},
    {"product_id": "B", "title": "Protector de pantalla iPhone 13, 2 unidades"},
    {"product_id": "C", "title": "Funda de silicona para Samsung Galaxy S21", "color": "negro"}
  ]}'
```

The response lists the products best first, each with its score, predicted ESCI label and probability of being an exact match. Individual stages: `make data features train ltr train-mono evaluate retrieval bench figures`. Check drift against the reference traffic with `python -m prodsearch.monitor --log artifacts/serving_log.jsonl`. A `Dockerfile` packages the API with the trained artefacts.

## Project structure

```
src/prodsearch/
  data.py        ESCI download preparation and query-level splits
  text.py        normalisation, multilingual tokeniser, n-gram feature hashing
  lexical.py     BM25 per field and match features (batch and per request)
  model.py       PyTorch semantic matcher, 3-part hinge loss
  train.py       training loop, early stopping, pair scoring
  ltr.py         LightGBM LambdaMART on lexical + neural features
  metrics.py     nDCG with ESCI gains, MRR, paired bootstrap, classification report
  evaluate.py    test-set report by system, marketplace and query type
  retrieval.py   catalogue retrieval with FAISS (exact and HNSW) vs BM25 and hybrid
  bench.py       latency, quantisation, ONNX export, model size
  ranker.py      online ranker shared by the API and the benchmark
  serve.py       FastAPI service with Prometheus metrics and request log
  monitor.py     PSI drift report
tests/           unit, model and API tests (synthetic data)
reports/         results.json/md, retrieval.json, bench.json, ltr.json, train_*.json
scripts/         download_data.sh, make_figures.py
```

## Hard-negative experiment preparation

After data preparation and lexical feature generation, mine high-BM25 products explicitly labeled Irrelevant for training queries:

```bash
python -m prodsearch.hard_negatives --max-per-query 3
```

This writes a new `artifacts/hard_negatives.parquet`, without modifying the original data, scores or reports. It mirrors the early-stopping split, excludes held-out query IDs and normalized text, and excludes products with conflicting known positive labels. Only existing human-labeled examples are selected; unjudged catalogue results are not assumed irrelevant. The candidate miner is unit-tested with synthetic data. It has not yet been incorporated into model training, and no retrieval accuracy gain is claimed.

## What I would improve next

- **Start the neural model from a pretrained multilingual transformer** and distil it into the two towers for serving. Everything here is trained from scratch on CPU, which keeps the neural model close to BM25 on its own.
- **Train the retriever with hard negatives** mined from BM25 and from the model's own FAISS index, so the embeddings can retrieve candidates and not only rerank them.
- **Use product descriptions,** which were left out to fit in 8 GB of RAM.
- **Cut the remaining latency.** Most of the time left per request is sparse-matrix work for the lexical features in Python. Caching per-product BM25 weights, or moving the lexical features into the search index, would remove most of it.
- **Validate online:** run in shadow mode first, then an interleaving or A/B test on clicks and purchases, read out with the same paired bootstrap.

## Data and credits

- Shopping Queries Dataset: Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search* (2022), [github.com/amazon-science/esci-data](https://github.com/amazon-science/esci-data), Apache 2.0. The data is downloaded by `scripts/download_data.sh` and is not stored in this repository.
- Nigam et al., *Semantic Product Search*, KDD 2019.
- Amazon Science, *Multilingual shopping systems*, 2020, and *Amazon product query competition draws more than 9,200 submissions*, 2022.

## Author

Frederick Tharun Theodore. [Portfolio](https://frederick-tharun.github.io) · [LinkedIn](https://www.linkedin.com/in/frederick-tharun-theodore) · [GitHub](https://github.com/Frederick-tharun)
