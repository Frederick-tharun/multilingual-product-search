import numpy as np
import torch

from prodsearch.model import ModelConfig, Ragged, SemanticMatcher, three_part_hinge
from prodsearch.text import FeatureHasher
from prodsearch.train import drop_tokens


def tiny():
    torch.manual_seed(0)
    return SemanticMatcher(ModelConfig(n_buckets=2**12, dim=16, hidden=32))


def test_forward_shapes_and_unit_norm_embeddings():
    m = tiny()
    h = FeatureHasher(n_buckets=2**12)
    qi, qo = h.encode_many(["red shoes", "phone case"])
    pi, po = h.encode_many(["red running shoes", "iphone case clear"])
    q = m.encode_query(torch.from_numpy(qi), torch.from_numpy(qo))
    assert q.shape == (2, 16)
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(2))
    cos, logits = m(torch.from_numpy(qi), torch.from_numpy(qo), torch.from_numpy(pi), torch.from_numpy(po))
    assert cos.shape == (2,) and logits.shape == (2, 4)
    g = m.expected_gain(logits)
    assert ((g >= 0) & (g <= 1)).all()


def test_three_part_hinge_is_zero_when_margins_hold():
    cos = torch.tensor([0.95, 0.1, 0.3])
    grade = torch.tensor([3, 0, 2])
    assert three_part_hinge(cos, grade, torch.tensor([0.0, 0.1, 0.0])).item() == 0.0
    assert three_part_hinge(torch.tensor([0.2]), torch.tensor([3]), torch.tensor([0.9])).item() > 0


def test_training_steps_reduce_loss():
    m = tiny()
    h = FeatureHasher(n_buckets=2**12)
    qi, qo = map(torch.from_numpy, h.encode_many(["red shoes"] * 8))
    pi, po = map(torch.from_numpy, h.encode_many(["red shoes size 9", "garden hose 50 ft"] * 4))
    grade = torch.tensor([3, 0] * 4)
    opt_s = torch.optim.SparseAdam(list(m.emb.parameters()), lr=0.05)
    opt_d = torch.optim.Adam([p for n, p in m.named_parameters() if not n.startswith("emb.")], lr=0.01)
    losses = []
    for _ in range(30):
        cos, logits = m(qi, qo, pi, po)
        loss = three_part_hinge(cos, grade, cos.roll(1)) + torch.nn.functional.cross_entropy(logits, grade)
        opt_s.zero_grad(); opt_d.zero_grad(); loss.backward(); opt_s.step(); opt_d.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_save_load_roundtrip(tmp_path):
    m = tiny().eval()
    m.save(tmp_path / "m.pt")
    m2 = SemanticMatcher.load(tmp_path / "m.pt")
    ids, off = torch.tensor([5, 6, 7]), torch.tensor([0])
    torch.testing.assert_close(m.encode_query(ids, off), m2.encode_query(ids, off))


def test_ragged_gather():
    r = Ragged(np.array([1, 2, 3, 4, 5, 6], dtype=np.int32), np.array([0, 2, 3]))
    ids, off = r.gather(np.array([2, 0]))
    assert ids.tolist() == [4, 5, 6, 1, 2] and off.tolist() == [0, 3]
    assert ids.dtype == torch.int64


def test_drop_tokens_keeps_one_per_bag():
    ids = torch.arange(1, 101)
    off = torch.tensor([0, 10, 60])
    new_ids, new_off = drop_tokens(ids, off, 0.9, np.random.default_rng(0))
    assert len(new_off) == 3 and len(new_ids) < 100
    lens = np.diff(np.append(new_off.numpy(), len(new_ids)))
    assert (lens >= 1).all()
