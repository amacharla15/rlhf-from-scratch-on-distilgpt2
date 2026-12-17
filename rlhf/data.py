"""Tokenization / batching for SFT and preference data (uses model.py steps 12-17)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from model import build_labels, collate_lm_batch, format_prompt, mask_prompt_labels


def encode_prompt_response(tokenizer, prompt: str, response: str, max_length: int = 96):
    """Prompt and response are tokenized separately and concatenated, so the
    prompt tokens are byte-identical to what the model sees at generation time.
    Returns (input_ids, n_prompt_tokens)."""
    p_ids = tokenizer(format_prompt(prompt))["input_ids"]
    r_ids = tokenizer(response)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p_ids + r_ids)[:max_length]
    return ids, min(len(p_ids), len(ids))


def sft_example(tokenizer, prompt, response, max_length=96):
    ids, n_prompt = encode_prompt_response(tokenizer, prompt, response, max_length)
    return {"input_ids": ids, "labels": mask_prompt_labels(build_labels(ids), n_prompt)}


def sft_batch(tokenizer, examples, max_length=96):
    return collate_lm_batch([sft_example(tokenizer, e["prompt"], e["response"], max_length)
                             for e in examples], tokenizer.eos_token_id)


def _response_batch(tokenizer, prompts, responses, max_length):
    rows = [sft_example(tokenizer, p, r, max_length) for p, r in zip(prompts, responses)]
    b = collate_lm_batch(rows, tokenizer.eos_token_id)
    b["response_mask"] = (b["labels"] != -100).long()
    del b["labels"]
    return b


def pair_batch(tokenizer, examples, max_length=96):
    """Chosen and rejected stacked into ONE right-padded batch of size 2B
    (rows [0, B) chosen, [B, 2B) rejected) for a single forward pass."""
    prompts = [e["prompt"] for e in examples]
    b = _response_batch(tokenizer, prompts + prompts,
                        [e["chosen"] for e in examples] + [e["rejected"] for e in examples],
                        max_length)
    b["n_pairs"] = len(examples)
    return b


def response_batch(tokenizer, prompts, responses, max_length=96):
    return _response_batch(tokenizer, prompts, responses, max_length)


def split_pair_batch(b):
    """Pair batch -> the dict format of model.reward_train_step."""
    n = b["n_pairs"]
    return {"chosen_input_ids": b["input_ids"][:n], "chosen_attention_mask": b["attention_mask"][:n],
            "rejected_input_ids": b["input_ids"][n:], "rejected_attention_mask": b["attention_mask"][n:]}
