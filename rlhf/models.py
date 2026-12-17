"""Loading/saving the pipeline's models: SFT policy, LoRA policies, reward model."""

from __future__ import annotations

import torch
from torch import nn

from rlhf.lora import inject_lora, load_lora_state_dict, lora_state_dict
from rlhf.utils import BASE_MODEL, CKPT, load_model

LORA_CFG = {"r": 16, "alpha": 32.0, "dropout": 0.0}
POLICY_METHODS = ("ppo", "grpo", "dpo", "ipo", "kto", "orpo", "simpo")


def sft_path():
    return CKPT / "sft"


def load_sft():
    return load_model(sft_path())


def new_lora_policy(seed: int = 0):
    """SFT weights frozen + fresh LoRA adapters. With adapters disabled this
    model *is* the SFT reference policy, so no second copy is needed."""
    return inject_lora(load_sft(), seed=seed, **LORA_CFG)


def save_lora(model, name: str, extra: dict | None = None):
    path = CKPT / name
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"lora": lora_state_dict(model), "lora_cfg": LORA_CFG, **(extra or {})}, path / "adapter.pt")


def load_policy(name: str):
    """'base' -> pretrained distilgpt2, 'sft' -> SFT model, else SFT + adapter."""
    if name == "base":
        return load_model(BASE_MODEL)
    if name == "sft":
        return load_sft()
    ckpt = torch.load(CKPT / name / "adapter.pt", map_location="cpu")
    model = inject_lora(load_sft(), **ckpt["lora_cfg"])
    load_lora_state_dict(model, ckpt["lora"])
    return model.eval()


def load_reward_model():
    """Reward bundle for model.score_with_reward: {'model', 'weight', 'bias'}."""
    ckpt = torch.load(CKPT / "rm" / "adapter.pt", map_location="cpu")
    model = inject_lora(load_sft(), **ckpt["lora_cfg"])
    load_lora_state_dict(model, ckpt["lora"])
    head = nn.Linear(model.config.n_embd, 1)
    head.load_state_dict(ckpt["head"])
    for p in list(model.parameters()) + list(head.parameters()):
        p.requires_grad = False
    return {"model": model.eval(), "weight": head.weight, "bias": head.bias,
            "norm": ckpt.get("norm", {"mean": 0.0, "std": 1.0})}
