"""Stage 3c (extension): GRPO against the learned reward model, LoRA policy.

python scripts/train_grpo.py

Differences from PPO (scripts/train_ppo.py):
  * G samples per prompt; advantage = reward standardised within its group
    (no value head, no GAE),
  * KL(policy || SFT) is a k3-estimated loss term, not part of the reward.
Same RM, prompts, rollout size (8 prompts x G=4 = 32 responses) and LoRA config as PPO.
"""
import argparse

import _bootstrap  # noqa: F401
import torch

from model import (clip_grad_norm, encode_prompts_left_padded, format_prompt, generate_ids, group_relative_advantages,
                   grpo_loss, masked_mean, per_token_kl, score_batch_with_reward, token_logprobs)
from rlhf import task
from rlhf.lora import adapters_disabled
from rlhf.models import load_reward_model, new_lora_policy, save_lora
from rlhf.optim import AdamW
from rlhf.utils import TRAINING_LOGS, Timer, load_tokenizer, save_json, set_seed, setup_torch


def token_logps(policy, ids, attn, resp):
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    logits = policy(input_ids=ids, attention_mask=attn, position_ids=pos).logits[:, :-1]
    return token_logprobs(logits, ids[:, 1:]), resp[:, 1:].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--prompts_per_iter", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--missing_eos_penalty", type=float, default=1.0)
    ap.add_argument("--no_std_scale", action="store_true", help="Dr. GRPO: mean-centre only")
    ap.add_argument("--save_every", type=int, default=20, help="also save adapters every N iterations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="grpo")
    args = ap.parse_args()
    setup_torch()
    set_seed(args.seed)

    tok = load_tokenizer()
    policy = new_lora_policy(seed=args.seed)
    policy.eval()  # dropout off throughout: log-probs must match old/reference exactly
    rm = load_reward_model()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = AdamW(params, lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    prompt_pool = task.build_prompts(4000, seed=7)  # same pool as PPO
    G = args.group_size
    N = args.prompts_per_iter * G

    log = {"args": vars(args), "iters": []}
    timer = Timer()
    for it in range(args.iterations):
        base = [prompt_pool[(it * args.prompts_per_iter + i) % len(prompt_pool)] for i in range(args.prompts_per_iter)]
        prompts = [p for p in base for _ in range(G)]  # consecutive groups
        p_ids, p_mask = encode_prompts_left_padded(tok, [format_prompt(p) for p in prompts])
        new, new_mask = generate_ids(policy, p_ids, p_mask, args.max_new_tokens, temperature=1.0,
                                     eos_token_id=tok.eos_token_id, generator=gen)
        ids, attn = torch.cat([p_ids, new], 1), torch.cat([p_mask, new_mask], 1)
        resp = torch.cat([torch.zeros_like(p_mask), new_mask], 1)
        texts = [tok.decode(r[m.bool()], skip_special_tokens=True).split(task.STOP_SEQUENCE)[0].strip()
                 for r, m in zip(new, new_mask)]
        ended = ((new == tok.eos_token_id) & new_mask.bool()).any(-1)
        with torch.no_grad():
            raw = torch.tensor(score_batch_with_reward(rm, tok, prompts, texts))
            score = (raw - rm["norm"]["mean"]) / rm["norm"]["std"] - args.missing_eos_penalty * (~ended).float()
            adv = group_relative_advantages(score, G, scale=not args.no_std_scale)
            old_logp, mask = token_logps(policy, ids, attn, resp)
            with adapters_disabled(policy):
                ref_logp, _ = token_logps(policy, ids, attn, resp)
        gold = [task.gold_reward(p, t) for p, t in zip(prompts, texts)]

        stats = []
        for _ in range(args.epochs):
            perm = torch.randperm(N, generator=gen)
            for s in range(0, N, args.minibatch):
                j = perm[s:s + args.minibatch]
                T = int(attn[j].sum(0).nonzero().max()) + 1
                logp, m = token_logps(policy, ids[j, :T], attn[j, :T], resp[j, :T])
                out = grpo_loss(logp, old_logp[j, :T - 1], ref_logp[j, :T - 1], adv[j], m,
                                clip_eps=args.clip_eps, beta=args.beta)
                opt.zero_grad()
                out["loss"].backward()
                clip_grad_norm(params, 1.0)
                opt.step()
                stats.append({k: float(v.detach()) for k, v in out.items()})

        rec = {"iter": it + 1, "rm_score": raw.mean().item(), "rm_score_norm": score.mean().item(),
               "gold": sum(gold) / len(gold),
               "kl": per_token_kl(old_logp, ref_logp, mask, "k1").sum(-1).mean().item(),
               "kl_k3": per_token_kl(old_logp, ref_logp, mask, "k3").sum(-1).mean().item(),
               "resp_len": mask.sum(-1).mean().item(), "eos_rate": ended.float().mean().item(),
               "zero_adv_groups": float((score.reshape(-1, G).std(-1) < 1e-6).float().mean()),
               # update stats are prefixed so they cannot overwrite rollout metrics (grpo_loss also returns "kl")
               **{f"update_{k}": sum(s[k] for s in stats) / len(stats) for k in stats[0]}, "time": timer()}
        log["iters"].append(rec)
        print(f"it {it + 1}/{args.iterations} rm {rec['rm_score']:.3f} gold {rec['gold']:.3f} kl {rec['kl']:.3f} "
              f"len {rec['resp_len']:.1f} eos {rec['eos_rate']:.2f} [{timer():.0f}s]")
        if (it + 1) % 10 == 0:
            print("   sample:", repr(prompts[0]), "->", repr(texts[0][:120]))
        if args.save_every and (it + 1) % args.save_every == 0 and it + 1 < args.iterations:
            save_lora(policy, f"{args.name}/it{it + 1}", {"method": "grpo"})

    log["train_seconds"] = timer()
    save_lora(policy, args.name, {"method": "grpo"})
    save_json(log, TRAINING_LOGS / f"{args.name}.json")
    print(f"saved {args.name} adapter ({timer():.0f}s)")


if __name__ == "__main__":
    main()
