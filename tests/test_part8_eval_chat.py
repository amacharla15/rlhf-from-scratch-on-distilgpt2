import torch

from model import (apply_stop_tokens, build_eval_prompt_set, chat, encode_prompts_left_padded,
                   generate_completions, generate_ids, score_batch_with_reward, score_with_reward,
                   stream_tokens, win_rate)
from rlhf.task import EVAL_TOPICS, TRAIN_TOPICS, topic_of


def test_eval_prompts_are_held_out():
    prompts = build_eval_prompt_set()
    assert len(prompts) == 72
    assert all(topic_of(p) in EVAL_TOPICS and topic_of(p) not in TRAIN_TOPICS for p in prompts)


def test_win_rate_and_stop_tokens():
    assert win_rate([1, 2, 3], [0, 2, 4]) == 0.5
    assert apply_stop_tokens("Hello there### Instruction", ["###", "\n\n"]) == "Hello there"
    assert apply_stop_tokens("abc", []) == "abc"


def test_kv_cache_generation_matches_hf_greedy(tiny_lm):
    """Our left-padded, KV-cached greedy loop must reproduce full recomputation."""
    ids = torch.randint(0, 95, (2, 6))
    mask = torch.ones_like(ids)
    ids[0, :2], mask[0, :2] = 0, 0  # left padding
    new, new_mask = generate_ids(tiny_lm, ids, mask, max_new_tokens=8, eos_token_id=None)
    for b in range(2):
        seq = ids[b, mask[b].bool()][None]
        for t in range(8):
            nxt = tiny_lm(seq).logits[0, -1].argmax()
            assert nxt == new[b, t]
            seq = torch.cat([seq, nxt.view(1, 1)], 1)
    assert new_mask.all()


def test_generation_stops_at_eos(tiny_lm):
    eos = int(tiny_lm(torch.tensor([[1, 2, 3]])).logits[0, -1].argmax())  # first greedy token
    new, m = generate_ids(tiny_lm, torch.tensor([[1, 2, 3]]), torch.ones(1, 3, dtype=torch.long),
                          max_new_tokens=5, eos_token_id=eos)
    assert new.shape[1] == 1 and m.tolist() == [[1]]


def test_end_to_end_text_api(tokenizer):
    # Random weights from tiny-gpt2's config: this test checks the text API plumbing, and the hub's
    # legacy .bin checkpoint for tiny-gpt2 cannot be loaded by newer torch (weights_only default).
    from transformers import AutoConfig, GPT2LMHeadModel
    torch.manual_seed(0)
    model = GPT2LMHeadModel(AutoConfig.from_pretrained("sshleifer/tiny-gpt2")).eval()
    prompts = build_eval_prompt_set()[:3]
    comps = generate_completions(model, tokenizer, prompts, max_new_tokens=5)
    assert len(comps) == 3 and all(isinstance(c, str) for c in comps)
    ids, mask = encode_prompts_left_padded(tokenizer, ["a", "a b c"])
    assert mask.tolist()[0][:2] == [0, 0]
    H = model.config.n_embd
    bundle = {"model": model, "weight": torch.randn(1, H), "bias": torch.zeros(1)}
    s = score_batch_with_reward(bundle, tokenizer, prompts, comps)
    assert abs(s[0] - score_with_reward(bundle, tokenizer, prompts[0], comps[0])) < 1e-4
    pieces = list(stream_tokens(model, tokenizer, "Hello", max_new_tokens=4, seed=0))
    assert all(isinstance(p, str) for p in pieces)
    streamed = []
    reply = chat(model, tokenizer, "Say hi.", system_prompt="You are helpful.", max_new_tokens=6,
                 on_token=streamed.append, seed=0)
    assert reply == "".join(streamed).strip()
