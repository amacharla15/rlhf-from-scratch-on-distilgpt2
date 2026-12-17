import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def tiny_lm():
    """Random-init 2-layer GPT-2 (no download needed)."""
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=97, n_positions=64, n_embd=32, n_layer=2, n_head=2,
                     bos_token_id=96, eos_token_id=96)
    return GPT2LMHeadModel(cfg).eval()


@pytest.fixture(scope="session")
def tokenizer():
    """Real GPT-2 tokenizer; tests that need it are skipped when offline."""
    try:
        from model import load_distilgpt2_tokenizer, set_pad_token_to_eos
        return set_pad_token_to_eos(load_distilgpt2_tokenizer("sshleifer/tiny-gpt2"))
    except Exception as e:  # pragma: no cover - network dependent
        pytest.skip(f"tokenizer unavailable: {e}")
