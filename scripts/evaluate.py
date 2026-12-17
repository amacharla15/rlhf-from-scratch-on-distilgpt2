"""Stage 4: evaluate every model on held-out-topic prompts.

python scripts/evaluate.py [--models base sft ppo dpo ...]

Metrics per model (72 prompts, topics never seen in any training stage):
  gold         mean programmatic gold reward of greedy responses (the "true" objective)
  gold parts   relevance / politeness / helpfulness / fluency
  rm           mean learned-reward-model score (the proxy that PPO optimised)
  win_gold     gold-judged win rate vs SFT (ties = 0.5)
  win_rm       RM-judged win rate vs SFT
  kl_sft       sequence KL(policy || SFT), Monte-Carlo over sampled responses
  len, distinct2   mean words per response; corpus distinct-bigram ratio (diversity)
"""
import argparse
import random

import _bootstrap  # noqa: F401
import numpy as np
import torch

from model import (batch_sequence_logprob, build_eval_prompt_set, encode_prompts_left_padded, format_prompt,
                   generate_completions, generate_ids, score_batch_with_reward, win_rate)
from rlhf import task
from rlhf.lora import adapters_disabled, lora_modules
from rlhf.models import load_policy, load_reward_model, load_sft
from rlhf.utils import CKPT, RESULTS, Timer, load_tokenizer, save_json, set_seed, setup_torch


@torch.no_grad()
def kl_to_sft(model, sft, tok, prompts, n_samples=2, max_new_tokens=40, seed=0):
    """E_{y~pi}[log pi(y|x) - log sft(y|x)] with temperature-1 samples."""
    g = torch.Generator().manual_seed(seed)
    vals = []
    for i in range(0, len(prompts), 24):
        chunk = [format_prompt(p) for p in prompts[i:i + 24]] * n_samples
        p_ids, p_mask = encode_prompts_left_padded(tok, chunk)
        new, new_mask = generate_ids(model, p_ids, p_mask, max_new_tokens, temperature=1.0,
                                     eos_token_id=tok.eos_token_id, generator=g)
        ids, attn = torch.cat([p_ids, new], 1), torch.cat([p_mask, new_mask], 1)
        resp = torch.cat([torch.zeros_like(p_mask), new_mask], 1)
        lp = batch_sequence_logprob(model, ids, attn, resp)
        if lora_modules(model):
            with adapters_disabled(model):
                lp_ref = batch_sequence_logprob(model, ids, attn, resp)
        else:
            lp_ref = batch_sequence_logprob(sft, ids, attn, resp)
        vals.extend((lp - lp_ref).tolist())
    return float(np.mean(vals))


def distinct2(texts):
    bigrams = [b for t in texts for b in zip(t.lower().split(), t.lower().split()[1:])]
    return len(set(bigrams)) / max(1, len(bigrams))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--out", default="eval")
    args = ap.parse_args()
    setup_torch()
    set_seed(0)
    order = ["grpo", "grpo_s1", "grpo_s2", "drgrpo", "drgrpo_s1", "drgrpo_s2", "ppo", "ppo_s1", "dpo", "ipo", "kto", "orpo", "simpo",
             "grpo_nokl", "grpo_g8"]
    intermediate = [f"{m}/it{k}" for m in order for k in (20, 40)]
    names = args.models or ["base", "sft"] + [m for m in order + intermediate if (CKPT / m / "adapter.pt").exists()]

    tok = load_tokenizer()
    rm = load_reward_model()
    sft = load_sft().eval()
    prompts = build_eval_prompt_set()
    timer = Timer()
    results, completions = {}, {}
    for name in names:
        model = sft if name == "sft" else load_policy(name).eval()
        comps = generate_completions(model, tok, prompts, max_new_tokens=args.max_new_tokens)
        comps_rm = [c if c else " " for c in comps]
        gold_parts = [task.gold_reward_components(p, c) for p, c in zip(prompts, comps)]
        gold = [task.gold_reward(p, c) for p, c in zip(prompts, comps)]
        rm_scores = score_batch_with_reward(rm, tok, prompts, comps_rm)
        results[name] = {
            "gold": float(np.mean(gold)),
            **{k: float(np.mean([g[k] for g in gold_parts])) for k in task.GOLD_WEIGHTS},
            "rm": float(np.mean(rm_scores)),
            "kl_sft": 0.0 if name == "sft" else kl_to_sft(model, sft, tok, prompts),
            "len": float(np.mean([len(c.split()) for c in comps])),
            "distinct2": distinct2(comps),
            "_gold": gold, "_rm": rm_scores,
        }
        completions[name] = comps
        print(f"{name:>6}: gold {results[name]['gold']:.3f} rm {results[name]['rm']:+.3f} "
              f"kl {results[name]['kl_sft']:.2f} len {results[name]['len']:.1f} [{timer():.0f}s]")

    ref = results["sft"]
    for name, r in results.items():
        r["win_gold"] = win_rate(r["_gold"], ref["_gold"])
        r["win_rm"] = win_rate(r["_rm"], ref["_rm"])
    # how well does the proxy track the truth across everything we generated?
    all_gold = np.concatenate([r["_gold"] for r in results.values()])
    all_rm = np.concatenate([r["_rm"] for r in results.values()])
    rank = lambda x: np.argsort(np.argsort(x))
    spearman = float(np.corrcoef(rank(all_gold), rank(all_rm))[0, 1])

    clean = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in results.items()}
    save_json({"n_prompts": len(prompts), "rm_gold_spearman": spearman, "models": clean,
               "per_prompt": {n: {"gold": r["_gold"], "rm": r["_rm"]} for n, r in results.items()}},
              RESULTS / f"{args.out}.json")

    cols = ["gold", "relevance", "politeness", "helpfulness", "fluency", "rm", "win_gold", "win_rm",
            "kl_sft", "len", "distinct2"]
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for n, r in clean.items():
        if "/" in n:
            continue
        lines.append(f"| {n} | " + " | ".join(f"{r[c]:.3f}" if c != "len" else f"{r[c]:.1f}" for c in cols) + " |")
    table = "\n".join(lines)
    (RESULTS / f"{args.out}_table.md").write_text(
        f"Held-out topics, {len(prompts)} prompts, greedy decoding. "
        f"Spearman(RM, gold) over all responses = {spearman:.3f}\n\n{table}\n")

    rng = random.Random(0)
    sample_idx = sorted(rng.sample(range(len(prompts)), 6))
    md = ["# Sample completions (held-out topics, greedy)\n"]
    for i in sample_idx:
        md.append(f"## {prompts[i]}\n")
        for n in [n for n in names if "/" not in n]:
            md.append(f"- **{n}** (gold {results[n]['_gold'][i]:.2f}, rm {results[n]['_rm'][i]:+.2f}): "
                      f"{completions[n][i]!r}")
        md.append("")
    (RESULTS / f"{args.out}_samples.md").write_text("\n".join(md))
    save_json(completions, RESULTS / f"{args.out}_completions.json")
    print("\n" + table + f"\n\nSpearman(RM, gold) = {spearman:.3f}")


if __name__ == "__main__":
    main()
