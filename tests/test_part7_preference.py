import math

import torch
import torch.nn.functional as F

from model import dpo_loss, dpo_ref_logratios, ipo_loss, kto_loss, orpo_loss, preference_reward_margins, simpo_loss


def test_dpo_at_reference_is_log2_and_gradient_direction():
    x = torch.tensor([-5.0, -7.0])
    assert torch.isclose(dpo_loss(x, x, x, x), torch.tensor(math.log(2)))
    pc = torch.tensor([-5.0], requires_grad=True)
    pr = torch.tensor([-6.0], requires_grad=True)
    dpo_loss(pc, pr, torch.tensor([-5.0]), torch.tensor([-6.0]), beta=0.1).backward()
    assert pc.grad < 0 and pr.grad > 0  # descent raises chosen, lowers rejected


def test_dpo_formula_and_label_smoothing():
    pc, pr, rc, rr = map(torch.tensor, ([-1.0], [-3.0], [-2.0], [-2.5]))
    h = dpo_ref_logratios(pc, pr, rc, rr)
    assert torch.isclose(h, torch.tensor([1.5])).all()
    assert torch.isclose(dpo_loss(pc, pr, rc, rr, beta=0.5), -F.logsigmoid(torch.tensor(0.75)))
    ls = dpo_loss(pc, pr, rc, rr, beta=0.5, label_smoothing=0.1)
    assert torch.isclose(ls, -0.9 * F.logsigmoid(torch.tensor(0.75)) - 0.1 * F.logsigmoid(torch.tensor(-0.75)))


def test_ipo_minimum_at_target():
    tau = 0.25
    rc = rr = pr = torch.tensor([0.0])
    pc = torch.tensor([1 / (2 * tau)])
    assert ipo_loss(pc, pr, rc, rr, tau).item() == 0.0
    assert ipo_loss(pc + 1, pr, rc, rr, tau).item() == 1.0  # penalises overshoot (DPO would not)


def test_kto():
    pol, ref = torch.tensor([-1.0, -1.0]), torch.tensor([-2.0, -2.0])
    des = torch.tensor([True, False])
    out = kto_loss(pol, ref, des, kl_ref_point=0.0, beta=1.0)
    expected = ((1 - torch.sigmoid(torch.tensor(1.0))) + (1 - torch.sigmoid(torch.tensor(-1.0)))) / 2
    assert torch.isclose(out, expected)
    # negative KL estimates are clamped to 0
    assert torch.isclose(kto_loss(pol, ref, des, -5.0, beta=1.0), out)


def test_orpo_and_simpo():
    c, r, nll = torch.tensor([-0.5]), torch.tensor([-2.0]), torch.tensor([0.5])
    lo = lambda lp: lp - math.log(1 - math.exp(lp))
    ref = 0.5 - 0.1 * math.log(1 / (1 + math.exp(-(lo(-0.5) - lo(-2.0)))))
    assert math.isclose(orpo_loss(c, r, nll, lam=0.1).item(), ref, rel_tol=1e-5)
    assert torch.isclose(simpo_loss(c, r, beta=2.0, gamma=1.0), -F.logsigmoid(torch.tensor(2.0)))
    m = preference_reward_margins(torch.tensor([-1.0]), torch.tensor([-3.0]), torch.tensor([-2.0]), torch.tensor([-2.0]), 0.1)
    assert math.isclose(m["margin"], 0.2, rel_tol=1e-5) and m["accuracy"] == 1.0
