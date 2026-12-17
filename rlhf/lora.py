"""LoRA as nn.Modules, built on the functional primitives in model.py (steps 28-33).

GPT-2 uses `Conv1D` layers whose weight is stored (in, out) rather than the
nn.Linear (out, in) convention; `LoRALinear` handles both.
"""

from __future__ import annotations

import contextlib

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from model import (freeze_base_params, init_lora_weights, lora_linear_forward, merge_lora)

DEFAULT_TARGETS = ("c_attn", "c_proj", "c_fc")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 32.0,
                 dropout: float = 0.0, seed: int | None = None):
        super().__init__()
        self.base = base
        self.transposed = isinstance(base, Conv1D)
        if self.transposed:
            in_f, out_f = base.weight.shape
        else:
            out_f, in_f = base.weight.shape
        A, B = init_lora_weights(in_f, out_f, r, seed=seed, dtype=base.weight.dtype)
        self.lora_A = nn.Parameter(A)
        self.lora_B = nn.Parameter(B)
        self.r, self.alpha, self.dropout = r, alpha, dropout
        self.enabled = True

    def weight_out_in(self) -> torch.Tensor:
        return self.base.weight.T if self.transposed else self.base.weight

    def forward(self, x):
        if not self.enabled:
            return self.base(x)
        return lora_linear_forward(x, self.weight_out_in(), self.base.bias, self.lora_A,
                                   self.lora_B, self.alpha, self.r, self.dropout, self.training)

    @torch.no_grad()
    def merged_base(self) -> nn.Module:
        W = merge_lora(self.weight_out_in(), self.lora_A, self.lora_B, self.alpha, self.r)
        self.base.weight.copy_(W.T if self.transposed else W)
        return self.base


def lora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def inject_lora(model: nn.Module, targets=DEFAULT_TARGETS, r: int = 16, alpha: float = 32.0,
                dropout: float = 0.0, seed: int = 0, freeze: bool = True) -> nn.Module:
    """Replace every Conv1D/Linear whose attribute name is in `targets` with a
    LoRALinear wrapper, then freeze everything except the adapters."""
    k = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, (Conv1D, nn.Linear)):
                setattr(parent, name, LoRALinear(child, r, alpha, dropout, seed=seed + k))
                k += 1
    if freeze:
        freeze_base_params(model)
    return model


@contextlib.contextmanager
def adapters_disabled(model: nn.Module):
    """Run the frozen base model: the reference policy at zero extra memory."""
    mods = lora_modules(model)
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m in mods:
            m.enabled = True


def lora_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, sd: dict) -> None:
    missing = set(sd) - set(model.state_dict())
    if missing:
        raise KeyError(f"unexpected LoRA keys: {sorted(missing)[:3]}")
    model.load_state_dict(sd, strict=False)


@torch.no_grad()
def merge_and_unload(model: nn.Module) -> nn.Module:
    """Fold adapters into the base weights and remove the wrappers."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merged_base())
    for p in model.parameters():
        p.requires_grad = True
    return model
