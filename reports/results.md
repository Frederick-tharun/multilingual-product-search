# Results on the ESCI test split (Task 1, reduced version)

| System | nDCG | MRR (first Exact) |
|---|---:|---:|
| Random order | 0.7512 | 0.6204 |
| BM25 (title, brand, colour, bullets) | 0.8307 | 0.7704 |
| Two-tower embedding cosine (neural) | 0.8204 | 0.7486 |
| Neural interaction head (expected gain) | 0.8273 | 0.7628 |
| LambdaMART, lexical features only | 0.8369 | 0.7831 |
| LambdaMART, lexical + neural features | 0.8494 | 0.8067 |

## nDCG by marketplace

| Locale | Queries | random | bm25_all | nn_cos | nn_gain | ltr_lexical | ltr_full |
|---|---:|---:|---:|---:|---:|---:|---:|
| es | 2,417 | 0.7382 | 0.8195 | 0.8128 | 0.8213 | 0.8292 | 0.8430 |
| jp | 3,123 | 0.7712 | 0.8585 | 0.8384 | 0.8451 | 0.8640 | 0.8718 |
| us | 8,956 | 0.7454 | 0.8239 | 0.8161 | 0.8228 | 0.8293 | 0.8433 |

## nDCG by query type

| Query type | Queries | random | bm25_all | nn_cos | nn_gain | ltr_lexical | ltr_full |
|---|---:|---:|---:|---:|---:|---:|---:|
| behavioral | 851 | 0.7778 | 0.8523 | 0.8329 | 0.8383 | 0.8555 | 0.8592 |
| negations | 1,763 | 0.7113 | 0.7897 | 0.7922 | 0.7968 | 0.7973 | 0.8085 |
| other | 10,637 | 0.7546 | 0.8341 | 0.8235 | 0.8310 | 0.8407 | 0.8545 |
| parse_pattern | 1,215 | 0.7596 | 0.8449 | 0.8242 | 0.8325 | 0.8502 | 0.8578 |

## Paired bootstrap tests (2,000 resamples over queries)

| A | B | delta nDCG (B - A) | 95% CI | p-value | B wins / losses |
|---|---|---:|---|---:|---:|
| bm25_all | nn_gain | -0.0033 | [-0.0056, -0.0011] | 0.9970 | 6,945 / 7,370 |
| bm25_all | ltr_lexical | +0.0062 | [+0.0047, +0.0076] | 0.0000 | 7,458 / 6,356 |
| ltr_lexical | ltr_full | +0.0125 | [+0.0111, +0.0139] | 0.0000 | 7,830 / 6,065 |
| bm25_all | ltr_full | +0.0187 | [+0.0171, +0.0203] | 0.0000 | 8,248 / 5,739 |

## ESCI 4-way classification (neural head)

Accuracy 0.4898, macro F1 0.3585. F1 per class: I 0.305, C 0.168, S 0.341, E 0.620.

## One multilingual model vs one model per language (neural head nDCG)

| Locale | Monolingual | Multilingual | delta | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| us | 0.8231 | 0.8228 | -0.0004 | [-0.0026, +0.0016] | 0.6330 |
| es | 0.8190 | 0.8213 | +0.0023 | [-0.0019, +0.0061] | 0.1330 |
| jp | 0.8424 | 0.8451 | +0.0027 | [-0.0007, +0.0059] | 0.0540 |
