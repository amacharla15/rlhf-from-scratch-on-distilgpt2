import torch
import torch.nn.functional as F

from model import (build_synthetic_preference_dataset, format_preference, pairwise_accuracy,
                   pairwise_reward_loss, reward_bce_loss, reward_head_forward, reward_train_step)
from rlhf.optim import AdamW
from rlhf.task import gold_reward


def test_preference_data_is_gold_consistent():
    data = build_synthetic_preference_dataset(100, seed=0)
    assert len(data) == 100
    for d in data:
        assert gold_reward(d["prompt"], d["chosen"]) > gold_reward(d["prompt"], d["rejected"])
    c, r = format_preference(data[0])
    assert c.endswith(data[0]["chosen"]) and r.endswith(data[0]["rejected"])


def test_reward_head_uses_last_real_token():
    h = torch.randn(2, 5, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]])  # right- and left-padded
    w, b = torch.randn(1, 4), torch.tensor([0.5])
    r = reward_head_forward(h, mask, w, b)
    assert torch.allclose(r, torch.stack([h[0, 2] @ w[0], h[1, 4] @ w[0]]) + 0.5)


def test_losses_and_accuracy():
    rc, rr = torch.tensor([2.0, 0.0, -1.0]), torch.tensor([1.0, 0.0, 1.0])
    assert torch.allclose(pairwise_reward_loss(rc, rr), -F.logsigmoid(rc - rr).mean())
    ref = 0.5 * (F.binary_cross_entropy_with_logits(rc, torch.ones(3))
                 + F.binary_cross_entropy_with_logits(rr, torch.zeros(3)))
    assert torch.allclose(reward_bce_loss(rc, rr), ref)
    assert abs(pairwise_accuracy(rc, rr) - 1 / 3) < 1e-6


def test_reward_train_step_learns(tiny_lm):
    torch.manual_seed(0)
    head = torch.nn.Linear(32, 1)
    backbone = lambda ids, attention_mask=None: tiny_lm.transformer(ids, attention_mask=attention_mask).last_hidden_state
    opt = AdamW(list(tiny_lm.parameters()) + list(head.parameters()), lr=3e-3)
    ids_c = torch.randint(0, 10, (8, 6))        # "chosen": low token ids
    ids_r = torch.randint(50, 60, (8, 7))       # "rejected": high token ids
    batch = {"chosen_input_ids": ids_c, "chosen_attention_mask": torch.ones_like(ids_c),
             "rejected_input_ids": ids_r, "rejected_attention_mask": torch.ones_like(ids_r)}
    out = [reward_train_step(backbone, head, batch, opt) for _ in range(40)]
    assert out[-1]["loss"] < 0.1 and out[-1]["accuracy"] == 1.0
