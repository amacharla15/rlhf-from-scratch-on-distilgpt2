"""Small shared helpers: seeding, model loading, JSON logging."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from model import load_distilgpt2_model, load_distilgpt2_tokenizer, set_pad_token_to_eos

BASE_MODEL = os.environ.get("RLHF_BASE_MODEL", "distilbert/distilgpt2")
ROOT = Path(__file__).resolve().parent.parent
CKPT = Path(os.environ.get("RLHF_CKPT_DIR", ROOT / "checkpoints"))
RESULTS = ROOT / "results"
TRAINING_LOGS = RESULTS / "training_logs"
FIGURES = RESULTS / "figures"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_torch(threads: int | None = None) -> None:
    torch.set_num_threads(threads or os.cpu_count() or 1)


def load_tokenizer(name: str = BASE_MODEL):
    return set_pad_token_to_eos(load_distilgpt2_tokenizer(name))


def load_model(path: str | Path = BASE_MODEL):
    return load_distilgpt2_model(str(path))


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0
