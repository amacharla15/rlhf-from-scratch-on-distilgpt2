import torch

from model import greedy_decode, sample_next_token, sample_with_temperature, top_k_filter, top_p_filter


def test_greedy():
    assert greedy_decode(torch.tensor([0.1, 3.0, -1.0])) == 1


def test_temperature_zero_is_greedy_and_low_temp_concentrates():
    logits = torch.tensor([1.0, 2.0, 1.5])
    assert sample_with_temperature(logits, 0.0) == 1
    g = torch.Generator().manual_seed(0)
    draws = [sample_with_temperature(logits, 0.05, generator=g) for _ in range(200)]
    assert sum(d == 1 for d in draws) >= 195


def test_top_k_keeps_exactly_k_batched():
    logits = torch.randn(4, 50)
    out = top_k_filter(logits, 5)
    assert (torch.isfinite(out).sum(-1) == 5).all()
    kept = torch.isfinite(out)
    assert (logits[kept].reshape(4, 5).min(-1).values >= logits[~kept].reshape(4, 45).max(-1).values).all()
    assert torch.equal(top_k_filter(logits, 0), logits)


def test_top_p_matches_reference_and_batches():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs.log()
    out = top_p_filter(logits, 0.7)  # 0.5 + 0.3 >= 0.7 -> keep 2
    assert torch.isfinite(out).tolist() == [True, True, False, False]
    batch = torch.stack([logits, logits.flip(0)])
    ob = top_p_filter(batch, 0.7)
    assert torch.isfinite(ob).tolist() == [[True, True, False, False], [False, False, True, True]]
    # p = 0 degrades to greedy rather than masking everything
    assert torch.isfinite(top_p_filter(logits, 0.0)).sum() == 1


def test_batched_sampler_respects_filters():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(8, 30)
    allowed = torch.isfinite(top_k_filter(logits, 3))
    for _ in range(20):
        tok = sample_next_token(logits, 1.0, top_k=3, generator=g)
        assert allowed[torch.arange(8), tok].all()
