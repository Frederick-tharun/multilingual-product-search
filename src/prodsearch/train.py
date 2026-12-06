"""Train the neural matching model and score every pair.

Run: ``python -m prodsearch.train`` (one multilingual model) or
``python -m prodsearch.train --locales us`` (a single-language model, for comparison).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import ART_DIR, REPORT_DIR, SEED
from .metrics import per_query_ndcg
from .model import ModelConfig, Ragged, SemanticMatcher, three_part_hinge
from .text import FeatureHasher, product_text


def build_token_cache(cfg: ModelConfig, out_dir=ART_DIR) -> tuple[Ragged, Ragged, pd.DataFrame]:
    """Hash every product and query once; reuse across runs."""
    pq_path, qq_path = out_dir / "product_ids.npz", out_dir / "query_ids.npz"
    pairs = pd.read_parquet(out_dir / "pairs.parquet")
    if pq_path.exists() and qq_path.exists():
        return Ragged.load(pq_path), Ragged.load(qq_path), pairs
    t0 = time.time()
    products = pd.read_parquet(out_dir / "products.parquet", columns=["pidx", "title", "brand", "color"])
    hasher = FeatureHasher(cfg.n_buckets, cfg.max_features)
    texts = (product_text(t, b, c) for t, b, c in zip(products["title"], products["brand"], products["color"]))
    flat, off = hasher.encode_many(texts)
    prod = Ragged(flat.astype(np.int32), off)  # int32 ids halve memory; buckets < 2**31
    extra_path = out_dir / "extra_train.parquet"
    all_q = pairs[["query_id", "query"]]
    if extra_path.exists():
        all_q = pd.concat([all_q, pd.read_parquet(extra_path, columns=["query_id", "query"])])
    queries = all_q.drop_duplicates("query_id").sort_values("query_id")
    # Query ids are dense row numbers into the query cache.
    qmax = int(queries["query_id"].max()) + 1
    q_text = np.full(qmax, "", dtype=object)
    q_text[queries["query_id"].to_numpy()] = queries["query"].to_numpy()
    flat, off = hasher.encode_many(q_text)
    qry = Ragged(flat.astype(np.int32), off)
    prod.save(pq_path)
    qry.save(qq_path)
    print(f"hashed {len(prod):,} products and {len(queries):,} queries in {time.time() - t0:.0f}s")
    return prod, qry, pairs


def drop_tokens(ids: torch.Tensor, offsets: torch.Tensor, p: float, rng: np.random.Generator):
    """Randomly drop hashed n-grams from each bag (keeping its first one) as regularisation.

    Most products appear for a single query, so without this the embedding table can
    memorise training pairs instead of learning n-grams that transfer to new queries.
    """
    if p <= 0:
        return ids, offsets
    n, b = len(ids), len(offsets)
    lens = np.diff(np.append(offsets.numpy(), n))
    keep = rng.random(n) > p
    keep[offsets.numpy()[lens > 0]] = True
    bag = np.repeat(np.arange(b), lens)
    counts = np.bincount(bag[keep], minlength=b)
    new_off = np.zeros(b, dtype=np.int64)
    np.cumsum(counts[:-1], out=new_off[1:])
    return ids[torch.from_numpy(keep)], torch.from_numpy(new_off)


@torch.no_grad()
def score_pairs(model: SemanticMatcher, prod: Ragged, qry: Ragged, df: pd.DataFrame,
                batch: int = 8192) -> pd.DataFrame:
    model.eval()
    q_idx = df["query_id"].to_numpy()
    p_idx = df["pidx"].to_numpy()
    cos, probs = [], []
    for s in range(0, len(df), batch):
        qi, qo = qry.gather(q_idx[s:s + batch])
        pi, po = prod.gather(p_idx[s:s + batch])
        c, logits = model(qi, qo, pi, po)
        cos.append(c.numpy())
        probs.append(logits.softmax(-1).numpy())
    cos = np.concatenate(cos)
    probs = np.concatenate(probs)
    out = pd.DataFrame({"example_id": df["example_id"].to_numpy(), "nn_cos": cos})
    for g, name in enumerate(["p_I", "p_C", "p_S", "p_E"]):
        out[name] = probs[:, g]
    out["nn_gain"] = probs @ np.asarray([0.0, 0.01, 0.1, 1.0])
    out["nn_grade"] = probs.argmax(1)
    return out


def train(locales: list[str] | None = None, epochs: int = 6, batch_size: int = 512,
          lr_emb: float = 0.003, lr_dense: float = 1e-3, ce_weight: float = 1.0, token_dropout: float = 0.2,
          cfg: ModelConfig | None = None, tag: str = "multilingual", threads: int = 2,
          seed: int = SEED, save: bool = True, extra: bool = True) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    cfg = cfg or ModelConfig()
    prod, qry, pairs = build_token_cache(cfg)
    if locales:
        pairs = pairs[pairs["locale"].isin(locales)]
    train_df = pairs[pairs["split"] == "train"]
    # Hold out 5% of training queries for early stopping.
    rng = np.random.default_rng(seed)
    tq = train_df["query_id"].unique()
    val_q = set(rng.choice(tq, size=max(1, int(0.05 * len(tq))), replace=False).tolist())
    val_df = train_df[train_df["query_id"].isin(val_q)]
    fit_df = train_df[~train_df["query_id"].isin(val_q)]
    extra_path = ART_DIR / "extra_train.parquet"
    if extra and extra_path.exists():
        ext = pd.read_parquet(extra_path, columns=["query_id", "pidx", "grade", "locale"])
        if locales:
            ext = ext[ext["locale"].isin(locales)]
        fit_df = pd.concat([fit_df[["query_id", "pidx", "grade"]], ext[["query_id", "pidx", "grade"]]])
    print(f"training on {len(fit_df):,} pairs, {fit_df['query_id'].nunique():,} queries", flush=True)

    model = SemanticMatcher(cfg)
    opt_sparse = torch.optim.SparseAdam(list(model.emb.parameters()), lr=lr_emb)
    dense = [p for n, p in model.named_parameters() if not n.startswith("emb.")]
    opt_dense = torch.optim.AdamW(dense, lr=lr_dense, weight_decay=1e-4)

    q_all = fit_df["query_id"].to_numpy()
    p_all = fit_df["pidx"].to_numpy()
    g_all = fit_df["grade"].to_numpy().astype(np.int64)
    history = []
    best = (-1.0, None)
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        order = rng.permutation(len(fit_df))
        tot, n = 0.0, 0
        for s in range(0, len(order), batch_size):
            b = order[s:s + batch_size]
            qi, qo = drop_tokens(*qry.gather(q_all[b]), token_dropout, rng)
            pi, po = drop_tokens(*prod.gather(p_all[b]), token_dropout, rng)
            grade = torch.from_numpy(g_all[b])
            q = model.encode_query(qi, qo)
            p = model.encode_product(pi, po)
            cos, logits = model.interact(q, p)
            # Random negatives: products paired with other queries in the batch.
            cos_rand = (q * p.roll(1, dims=0)).sum(-1)
            loss = three_part_hinge(cos, grade, cos_rand) + ce_weight * F.cross_entropy(logits, grade)
            opt_sparse.zero_grad()
            opt_dense.zero_grad()
            loss.backward()
            opt_sparse.step()
            opt_dense.step()
            tot += loss.item() * len(b)
            n += len(b)
        scored = score_pairs(model, prod, qry, val_df)
        v = val_df[["query_id", "grade"]].reset_index(drop=True).join(scored)
        nd_cos = per_query_ndcg(v, "nn_cos").mean()
        nd_gain = per_query_ndcg(v, "nn_gain").mean()
        acc = float((v["nn_grade"] == v["grade"]).mean())
        rec = {"epoch": ep, "loss": round(tot / n, 4), "val_ndcg_cos": round(float(nd_cos), 4),
               "val_ndcg_head": round(float(nd_gain), 4), "val_acc": round(acc, 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(rec, flush=True)
        if nd_gain > best[0]:
            best = (nd_gain, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])

    result = {"tag": tag, "locales": locales or "all", "config": cfg.__dict__,
              "train": {"pairs": int(len(fit_df)), "queries": int(fit_df["query_id"].nunique()),
                        "extra_large_version_queries": bool(extra and extra_path.exists()), "epochs": epochs, "batch_size": batch_size, "lr_emb": lr_emb, "lr_dense": lr_dense,
                        "ce_weight": ce_weight, "token_dropout": token_dropout},
              "history": history, "best_val_ndcg_head": round(float(best[0]), 4)}
    if save:
        ART_DIR.mkdir(exist_ok=True)
        model.save(ART_DIR / f"model_{tag}.pt")
        eval_df = pairs[pairs["split"].isin(["ltr", "test"])]
        scored = score_pairs(model, prod, qry, eval_df)
        scored.to_parquet(ART_DIR / f"neural_scores_{tag}.parquet", index=False)
        REPORT_DIR.mkdir(exist_ok=True)
        (REPORT_DIR / f"train_{tag}.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--locales", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr-emb", type=float, default=0.003)
    ap.add_argument("--token-dropout", type=float, default=0.2)
    ap.add_argument("--no-extra", action="store_true", help="train on the reduced version only")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--shared-tower", action="store_true")
    args = ap.parse_args()
    tag = args.tag or ("multilingual" if not args.locales else "mono_" + "_".join(args.locales))
    train(args.locales, epochs=args.epochs, batch_size=args.batch_size, tag=tag, threads=args.threads,
          lr_emb=args.lr_emb, token_dropout=args.token_dropout, cfg=ModelConfig(dim=args.dim, shared_tower=args.shared_tower),
          save=not args.no_save, extra=not args.no_extra)


if __name__ == "__main__":
    main()
