"""Neural query-product matching model (PyTorch), trained from scratch on CPU.

Design follows two Amazon publications:

* Semantic Product Search (Nigam et al., KDD 2019): one shared embedding table for query
  and product tokens, hashed n-gram tokens with mean pooling, and a 3-part hinge loss that
  separates exact matches, shown-but-not-chosen products and random products.
* Multilingual shopping systems (Amazon Science, WSDM 2020): one model trained on several
  languages at once, with a shared classifier whose first layer combines the query and
  product encodings with an element-wise (Hadamard) product.

The two towers give embeddings for fast retrieval (cosine similarity, see retrieval.py);
the interaction head classifies each pair as Exact / Substitute / Complement / Irrelevant.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GRADE_GAINS


@dataclass
class ModelConfig:
    n_buckets: int = 2**19
    dim: int = 128
    hidden: int = 256
    dropout: float = 0.1
    max_features: int = 256
    shared_tower: bool = False  # one tower for queries and products (identical text -> identical vector)


class Tower(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.norm(x + self.ff(x)), dim=-1)


class SemanticMatcher(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.EmbeddingBag(cfg.n_buckets, cfg.dim, mode="mean", sparse=True, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.1)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.query_tower = Tower(cfg.dim)
        self.product_tower = self.query_tower if cfg.shared_tower else Tower(cfg.dim)
        self.head = nn.Sequential(
            nn.Linear(4 * cfg.dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 4),
        )
        self.register_buffer("gains", torch.tensor(GRADE_GAINS, dtype=torch.float32))

    def encode_query(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.query_tower(self.emb(ids, offsets))

    def encode_product(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.product_tower(self.emb(ids, offsets))

    def interact(self, q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = (q * p).sum(-1)
        logits = self.head(torch.cat([q, p, q * p, (q - p).abs()], dim=-1))
        return cos, logits

    def forward(self, q_ids, q_off, p_ids, p_off):
        return self.interact(self.encode_query(q_ids, q_off), self.encode_product(p_ids, p_off))

    def expected_gain(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected nDCG gain of a pair under the predicted class distribution."""
        return logits.softmax(-1) @ self.gains

    def save(self, path) -> None:
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "SemanticMatcher":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        m = cls(ModelConfig(**ckpt["config"]))
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m


def three_part_hinge(cos: torch.Tensor, grade: torch.Tensor, cos_random: torch.Tensor,
                     high: float = 0.9, mid: float = 0.55, low: float = 0.2) -> torch.Tensor:
    """3-part hinge loss from Nigam et al. (2019), mapped to ESCI labels.

    Exact matches should score above ``high``; products that were shown for the query but
    are not exact (Substitute, Complement, Irrelevant) below ``mid``; random products from
    other queries below ``low``.
    """
    exact = grade == 3
    pos = F.relu(high - cos) * exact
    shown_neg = F.relu(cos - mid) * (~exact)
    rand = F.relu(cos_random - low)
    return (pos + shown_neg).mean() + rand.mean()


class Ragged:
    """Variable-length id lists stored flat, gathered into EmbeddingBag batches."""

    def __init__(self, flat: np.ndarray, offsets: np.ndarray):
        self.flat = flat
        self.offsets = offsets
        self.lengths = np.diff(np.append(offsets, len(flat)))

    def __len__(self) -> int:
        return len(self.offsets)

    def gather(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        lens = self.lengths[idx]
        starts = self.offsets[idx]
        new_off = np.zeros(len(idx), dtype=np.int64)
        np.cumsum(lens[:-1], out=new_off[1:])
        pos = np.repeat(starts - new_off, lens) + np.arange(lens.sum())
        return torch.from_numpy(self.flat[pos].astype(np.int64)), torch.from_numpy(new_off)

    def save(self, path) -> None:
        np.savez(path, flat=self.flat, offsets=self.offsets)

    @classmethod
    def load(cls, path) -> "Ragged":
        z = np.load(path)
        return cls(z["flat"], z["offsets"])
