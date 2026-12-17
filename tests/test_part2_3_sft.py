import numpy as np
import torch
import torch.nn.functional as F

from model import (IGNORE_INDEX, accumulate_gradients, adamw_update, apply_template,
                   build_synthetic_instruction_dataset, clip_grad_norm, collate_lm_batch,
                   cross_entropy_loss, evaluate_loss, format_example, iterate_minibatches,
                   linear_warmup_schedule, lm_loss, make_attention_mask, mask_prompt_labels,
                   pad_batch, shift_logits_and_labels, sft_train_step, train_val_split)
from rlhf.optim import AdamW


def test_dataset_and_template():
    data = build_synthetic_instruction_dataset(50, seed=0)
    assert len(data) == 50 and set(data[0]) == {"prompt", "response"}
    s = format_example(data[0])
    assert s.startswith("### Instruction:\n") and "\n\n### Response:\n" in s
    assert apply_template(data[:3]) == [format_example(d) for d in data[:3]]


def test_masking_padding_collate():
    assert mask_prompt_labels([1, 2, 3], 5) == [IGNORE_INDEX] * 3
    assert pad_batch([[1], [2, 3, 4]], 0) == [[1, 0, 0], [2, 3, 4]]
    assert make_attention_mask([[5, 0, 0]], 0) == [[1, 0, 0]]
    # pad_id == a real token id: collate must still use lengths
    b = collate_lm_batch([{"input_ids": [7, 9, 9]}, {"input_ids": [9]}], pad_id=9)
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert b["labels"].tolist() == [[7, 9, 9], [9, IGNORE_INDEX, IGNORE_INDEX]]


def test_minibatches_and_split():
    data = list(range(10))
    batches = list(iterate_minibatches(data, 4, seed=1))
    assert [len(b) for b in batches] == [4, 4, 2] and sorted(sum(batches, [])) == data
    tr, va = train_val_split(data, 0.2, seed=0)
    assert len(va) == 2 and sorted(tr + va) == data
    assert train_val_split(data, 0.2, seed=0) == (tr, va)


def test_cross_entropy_matches_torch():
    logits = torch.randn(3, 7, 11)
    labels = torch.randint(0, 11, (3, 7))
    labels[0, :3] = IGNORE_INDEX
    sl, sy = shift_logits_and_labels(logits, labels)
    assert sl.shape == (3, 6, 11) and torch.equal(sy, labels[:, 1:])
    ref = F.cross_entropy(sl.reshape(-1, 11), sy.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.allclose(cross_entropy_loss(sl, sy), ref, atol=1e-6)
    assert cross_entropy_loss(sl, torch.full_like(sy, IGNORE_INDEX)).item() == 0.0


def test_adamw_matches_torch_optim():
    torch.manual_seed(0)
    p_ref = torch.nn.Parameter(torch.randn(5, 3))
    p = p_ref.detach().clone()
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    opt = torch.optim.AdamW([p_ref], lr=1e-2, weight_decay=0.1)
    for t in range(1, 6):
        g = torch.randn(5, 3)
        p_ref.grad = g.clone()
        opt.step()
        p, m, v = adamw_update(p, g, m, v, t, lr=1e-2, weight_decay=0.1)
    assert torch.allclose(p, p_ref.detach(), atol=1e-6)
    # numpy works too
    pn, _, _ = adamw_update(np.ones(2), np.ones(2), np.zeros(2), np.zeros(2), 1, lr=0.1, weight_decay=0)
    assert np.allclose(pn, 0.9)


def test_warmup_schedule():
    lrs = [linear_warmup_schedule(s, 10, 110, 1.0) for s in range(111)]
    assert lrs[0] == 0 and abs(lrs[5] - 0.5) < 1e-9 and lrs[10] == 1.0
    assert abs(lrs[60] - 0.5) < 1e-9 and lrs[110] == 0.0


def test_clip_grad_norm_matches_torch():
    a = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(3)]
    b = [torch.nn.Parameter(x.detach().clone()) for x in a]
    for x, y in zip(a, b):
        x.grad = torch.randn_like(x) * 5
        y.grad = x.grad.clone()
    n1 = clip_grad_norm(a, 1.0)
    n2 = torch.nn.utils.clip_grad_norm_(b, 1.0)
    assert torch.allclose(n1, n2)
    for x, y in zip(a, b):
        assert torch.allclose(x.grad, y.grad, atol=1e-6)


def _batch(n, T=10, V=97, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V - 1, (n, T), generator=g)
    labels = ids.clone()
    labels[:, :3] = IGNORE_INDEX
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def test_gradient_accumulation_equals_full_batch(tiny_lm):
    full = _batch(4)
    tiny_lm.zero_grad()
    lm_loss(tiny_lm, full).backward()
    g_full = [p.grad.clone() for p in tiny_lm.parameters()]
    tiny_lm.zero_grad()
    micro = [{k: v[i:i + 2] for k, v in full.items()} for i in (0, 2)]
    accumulate_gradients(tiny_lm, micro)
    for p, g in zip(tiny_lm.parameters(), g_full):
        assert torch.allclose(p.grad, g, atol=1e-5)


def test_sft_overfits_one_batch(tiny_lm):
    b = _batch(4, seed=3)
    opt = AdamW(tiny_lm.parameters(), lr=3e-3)
    first = evaluate_loss(tiny_lm, [b])
    for _ in range(60):
        sft_train_step(tiny_lm, b, opt)
    assert evaluate_loss(tiny_lm, [b]) < 0.3 * first
