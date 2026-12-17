import torch

from model import count_trainable_params, freeze_base_params, init_lora_weights, lora_delta, lora_linear_forward, merge_lora
from rlhf.lora import adapters_disabled, inject_lora, lora_modules, merge_and_unload


def test_lora_math():
    torch.manual_seed(0)
    x, W, b = torch.randn(5, 8), torch.randn(6, 8), torch.randn(6)
    A, B = torch.randn(2, 8), torch.randn(6, 2)
    y = lora_linear_forward(x, W, b, A, B, alpha=4, r=2)
    assert torch.allclose(y, x @ merge_lora(W, A, B, 4, 2).T + b, atol=1e-5)
    assert torch.allclose(lora_delta(A, B, 4, 2), 2 * B @ A)


def test_init_is_identity():
    A, B = init_lora_weights(8, 6, 4, seed=0)
    assert A.shape == (4, 8) and B.shape == (6, 4) and (B == 0).all() and A.abs().max() > 0


def test_inject_freeze_count_merge(tiny_lm):
    ids = torch.randint(0, 96, (2, 9))
    before = tiny_lm(ids).logits
    _, total0 = count_trainable_params(tiny_lm)
    inject_lora(tiny_lm, r=4, alpha=8)
    trainable, total = count_trainable_params(tiny_lm)
    assert len(lora_modules(tiny_lm)) == 2 * 4  # c_attn, attn.c_proj, c_fc, mlp.c_proj per layer
    assert 0 < trainable < 0.5 * total and total > total0
    assert all(("lora_" in n) == p.requires_grad for n, p in tiny_lm.named_parameters())
    assert torch.allclose(tiny_lm(ids).logits, before, atol=1e-5)  # B = 0 at init
    for m in lora_modules(tiny_lm):
        torch.nn.init.normal_(m.lora_B, std=0.1)
    adapted = tiny_lm(ids).logits
    assert not torch.allclose(adapted, before, atol=1e-3)
    with adapters_disabled(tiny_lm):
        assert torch.allclose(tiny_lm(ids).logits, before, atol=1e-5)
    merge_and_unload(tiny_lm)
    assert not lora_modules(tiny_lm)
    assert torch.allclose(tiny_lm(ids).logits, adapted, atol=1e-4)


def test_freeze_base_params_keywords(tiny_lm):
    freeze_base_params(tiny_lm, ("ln_f",))
    assert count_trainable_params(tiny_lm)[0] == 2 * 32
