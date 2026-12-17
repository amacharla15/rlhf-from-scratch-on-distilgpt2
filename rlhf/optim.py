"""Optimizer + LR schedule objects wrapping the functional steps 22-23 in model.py."""

from __future__ import annotations

import torch

from model import adamw_update, linear_warmup_schedule


class AdamW:
    """Minimal AdamW driven by `model.adamw_update` (no torch.optim inside).

    Mirrors the torch.optim interface the training steps rely on
    (`param_groups`, `zero_grad`, `step`). Following common practice, 1-D
    parameters (biases, LayerNorm gains) are not weight-decayed.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        params = [p for p in params if p.requires_grad]
        self.param_groups = [{"params": params, "lr": lr}]
        self.betas, self.eps, self.weight_decay = betas, eps, weight_decay
        self.state: dict = {}
        self.t = 0

    def zero_grad(self):
        for g in self.param_groups:
            for p in g["params"]:
                p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state.get(p)
                if st is None:
                    st = self.state[p] = {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
                wd = self.weight_decay if p.ndim >= 2 else 0.0
                new_p, st["m"], st["v"] = adamw_update(p, p.grad, st["m"], st["v"], self.t,
                                                       g["lr"], b1, b2, self.eps, wd)
                p.copy_(new_p)


class WarmupLinear:
    def __init__(self, optimizer, base_lr, warmup_steps, total_steps):
        self.opt, self.base_lr = optimizer, base_lr
        self.warmup, self.total = warmup_steps, total_steps
        self.n = 0
        self._apply()

    def _apply(self):
        lr = linear_warmup_schedule(self.n, self.warmup, self.total, self.base_lr)
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    def step(self):
        self.n += 1
        return self._apply()

    @property
    def lr(self):
        return self.opt.param_groups[0]["lr"]
