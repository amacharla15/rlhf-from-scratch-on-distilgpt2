import torch

from model import (batch_sequence_logprob, clipped_surrogate, compute_returns, entropy_bonus,
                   gae_advantages, kl_penalized_reward, per_token_kl, policy_ratio, ppo_loss,
                   sequence_logprob, shift_logits_and_labels, token_logprobs, value_function_loss)


def test_sequence_logprob_matches_log_softmax():
    logits, labels = torch.randn(2, 5, 9), torch.randint(0, 9, (2, 5))
    ref = torch.log_softmax(logits, -1).gather(-1, labels[..., None]).squeeze(-1)
    assert torch.allclose(token_logprobs(logits, labels), ref, atol=1e-5)
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
    assert torch.allclose(sequence_logprob(logits, labels, mask), (ref * mask).sum(-1), atol=1e-5)
    assert torch.allclose(sequence_logprob(logits, labels, mask, average=True),
                          (ref * mask).sum(-1) / mask.sum(-1), atol=1e-5)


def test_kl_estimators():
    lp, ref = torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -1.0])
    assert torch.allclose(per_token_kl(lp, ref), lp - ref)
    k3 = per_token_kl(lp, ref, estimator="k3")
    assert (k3 >= 0).all() and per_token_kl(lp, lp, estimator="k3").abs().max() == 0


def test_returns_and_gae_against_naive_loops():
    torch.manual_seed(0)
    r, v = torch.randn(3, 6), torch.randn(3, 6)
    gamma, lam = 0.9, 0.8
    G = compute_returns(r, gamma)
    for b in range(3):
        for t in range(6):
            assert torch.isclose(G[b, t], sum(gamma ** k * r[b, t + k] for k in range(6 - t)), atol=1e-5)
    adv, ret = gae_advantages(r, v, gamma, lam)
    for b in range(3):
        deltas = [r[b, t] + gamma * (v[b, t + 1] if t < 5 else 0) - v[b, t] for t in range(6)]
        for t in range(6):
            ref = sum((gamma * lam) ** k * deltas[t + k] for k in range(6 - t))
            assert torch.isclose(adv[b, t], ref, atol=1e-5)
    assert torch.allclose(ret, adv + v)
    # lam = 1, V = 0  ->  advantages are just discounted returns
    assert torch.allclose(gae_advantages(r, torch.zeros_like(r), gamma, 1.0)[0], G, atol=1e-5)


def test_gae_respects_mask():
    r = torch.tensor([[0.0, 1.0, 5.0]])
    adv, _ = gae_advantages(r, torch.zeros_like(r), 1.0, 1.0, mask=torch.tensor([[1.0, 1.0, 0.0]]))
    assert adv.tolist() == [[1.0, 1.0, 0.0]]


def test_clipping_behaviour():
    adv = torch.tensor([1.0, -1.0])
    assert torch.allclose(policy_ratio(torch.tensor([0.0]), torch.tensor([0.0])), torch.ones(1))
    # ratio 2 with positive advantage is clipped to 1.2; with negative advantage min picks 2*-1
    loss = clipped_surrogate(torch.tensor([2.0, 2.0]), adv, 0.2)
    assert torch.isclose(loss, -torch.tensor((1.2 - 2.0) / 2))
    ratio = torch.tensor([2.0, 2.0], requires_grad=True)
    clipped_surrogate(ratio, adv, 0.2).backward()
    assert ratio.grad[0] == 0 and ratio.grad[1] != 0


def test_value_loss_and_entropy():
    v, R = torch.tensor([1.0, 2.0]), torch.tensor([0.0, 2.0])
    assert torch.isclose(value_function_loss(v, R), torch.tensor(0.25))
    clipped = value_function_loss(v, R, old_values=torch.tensor([0.0, 2.0]), clip_eps=0.5)
    assert torch.isclose(clipped, torch.tensor(0.25))  # max(unclipped, clipped)
    logits = torch.randn(2, 3, 7)
    ref = torch.distributions.Categorical(logits=logits).entropy().mean()
    assert torch.isclose(entropy_bonus(logits), ref, atol=1e-5)


def test_ppo_loss_and_kl_reward():
    B, T = 2, 4
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]).float()
    lp = torch.randn(B, T)
    out = ppo_loss(lp, lp, torch.randn(B, T), torch.zeros(B, T), torch.zeros(B, T), mask,
                   logits=torch.randn(B, T, 5), ent_coef=0.01)
    assert out["approx_kl"].abs() < 1e-6 and out["clipfrac"] == 0
    rewards, kl = kl_penalized_reward(torch.tensor([1.0, 2.0]), lp, lp - 0.1, mask, beta=0.5)
    assert torch.allclose(kl, 0.1 * mask)
    assert torch.isclose(rewards[0, 2], torch.tensor(1.0 - 0.05)) and rewards[0, 3] == 0
    assert torch.isclose(rewards[1, 3], torch.tensor(2.0 - 0.05))


def test_batch_sequence_logprob_left_padding_invariant(tiny_lm):
    ids = torch.randint(0, 96, (1, 7))
    resp = torch.tensor([[0, 0, 0, 0, 1, 1, 1]])
    lp_plain = batch_sequence_logprob(tiny_lm, ids, torch.ones_like(ids), resp)
    padded = torch.cat([torch.full((1, 3), 5), ids], 1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones_like(ids)], 1)
    lp_pad = batch_sequence_logprob(tiny_lm, padded, mask, torch.cat([torch.zeros(1, 3, dtype=torch.long), resp], 1))
    assert torch.allclose(lp_plain, lp_pad, atol=1e-4)
    logits, labels = shift_logits_and_labels(tiny_lm(ids).logits, ids)
    assert torch.allclose(lp_plain, sequence_logprob(logits, labels, resp[:, 1:]), atol=1e-4)


def test_grpo_extension():
    from model import group_relative_advantages, grpo_loss
    r = torch.tensor([1.0, 2.0, 3.0, 10.0, 10.0, 10.0])
    adv = group_relative_advantages(r, 3)
    assert torch.allclose(adv[:3], torch.tensor([-1.0, 0.0, 1.0]), atol=1e-4)
    assert adv[3:].abs().max() < 1e-4  # identical rewards -> no learning signal
    lp = torch.randn(3, 4)
    mask = torch.ones(3, 4)
    out = grpo_loss(lp, lp, lp, adv[:3], mask, beta=0.1)
    assert out["kl"].abs() < 1e-6 and out["loss"].abs() < 1e-6  # zero-mean adv, ratio 1, no KL


def test_dr_grpo_unscaled_advantages():
    from model import group_relative_advantages
    r = torch.tensor([1.0, 1.01, 5.0, 7.0])
    scaled = group_relative_advantages(r, 2)
    unscaled = group_relative_advantages(r, 2, scale=False)
    # a 0.01 reward gap becomes a full +-0.71 advantage when std-scaled
    assert torch.allclose(scaled[:2].abs(), scaled[2:].abs(), atol=1e-2)
    assert torch.allclose(unscaled, torch.tensor([-0.005, 0.005, -1.0, 1.0]), atol=1e-6)
