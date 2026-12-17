"""Stage 3a: PPO against the learned reward model (InstructGPT recipe, LoRA policy).

python scripts/train_ppo.py

Per iteration:
  1. sample responses from the current policy for a batch of training prompts
  2. score them with the frozen reward model (normalised); the gold judge is
     computed too but ONLY logged -- it never touches the update
  3. per-token reward = -beta * KL(policy || SFT reference), RM score on the last token
  4. GAE advantages from a value head on the policy's hidden states
  5. several epochs of clipped-PPO minibatch updates
"""
import argparse

import _bootstrap  # noqa: F401
import torch

from model import (clip_grad_norm, encode_prompts_left_padded, format_prompt, gae_advantages, generate_ids,
                   kl_penalized_reward, masked_mean, per_token_kl, ppo_loss, score_batch_with_reward,
                   token_logprobs)
from rlhf import task
from rlhf.lora import adapters_disabled
from rlhf.models import load_reward_model, new_lora_policy, save_lora
from rlhf.optim import AdamW
from rlhf.utils import TRAINING_LOGS, Timer, load_tokenizer, save_json, set_seed, setup_torch


def forward_policy(policy, value_head, ids, attn, resp_mask, with_logits=False):
    """Token log-probs, values and mask aligned to actions ids[:, 1:]."""
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    out = policy(input_ids=ids, attention_mask=attn, position_ids=pos, output_hidden_states=True)
    logits = out.logits[:, :-1]
    logp = token_logprobs(logits, ids[:, 1:])
    values = value_head(out.hidden_states[-1][:, :-1]).squeeze(-1)
    mask = resp_mask[:, 1:].float()
    return logp, values, mask, (logits if with_logits else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--rollout_batch", type=int, default=32)
    ap.add_argument("--minibatch", type=int, default=16)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl_coef", type=float, default=0.05)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--vf_coef", type=float, default=0.1)
    ap.add_argument("--ent_coef", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--missing_eos_penalty", type=float, default=1.0)
    ap.add_argument("--save_every", type=int, default=20, help="also save adapters every N iterations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="ppo")
    args = ap.parse_args()
    setup_torch()
    set_seed(args.seed)

    tok = load_tokenizer()
    policy = new_lora_policy(seed=args.seed)
    value_head = torch.nn.Linear(policy.config.n_embd, 1)
    torch.nn.init.zeros_(value_head.weight)
    torch.nn.init.zeros_(value_head.bias)
    rm = load_reward_model()
    params = [p for p in policy.parameters() if p.requires_grad] + list(value_head.parameters())
    opt = AdamW(params, lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    prompt_pool = task.build_prompts(4000, seed=7)  # training topics only

    log = {"args": vars(args), "iters": []}
    timer = Timer()
    for it in range(args.iterations):
        # ---------------- rollout ----------------
        policy.eval()
        prompts = [prompt_pool[(it * args.rollout_batch + i) % len(prompt_pool)] for i in range(args.rollout_batch)]
        p_ids, p_mask = encode_prompts_left_padded(tok, [format_prompt(p) for p in prompts])
        new, new_mask = generate_ids(policy, p_ids, p_mask, args.max_new_tokens, temperature=1.0,
                                     eos_token_id=tok.eos_token_id, generator=gen)
        ids = torch.cat([p_ids, new], 1)
        attn = torch.cat([p_mask, new_mask], 1)
        resp = torch.cat([torch.zeros_like(p_mask), new_mask], 1)
        texts = [task_text for task_text in (tok.decode(r[m.bool()], skip_special_tokens=True)
                                             for r, m in zip(new, new_mask))]
        texts = [t.split(task.STOP_SEQUENCE)[0].strip() for t in texts]
        ended = ((new == tok.eos_token_id) & new_mask.bool()).any(-1)

        with torch.no_grad():
            raw = torch.tensor(score_batch_with_reward(rm, tok, prompts, texts))
            score = (raw - rm["norm"]["mean"]) / rm["norm"]["std"]
            score = score - args.missing_eos_penalty * (~ended).float()
            old_logp, old_values, mask, _ = forward_policy(policy, value_head, ids, attn, resp)
            with adapters_disabled(policy):
                ref_logp, _, _, _ = forward_policy(policy, value_head, ids, attn, resp)
            rewards, kl = kl_penalized_reward(score, old_logp, ref_logp, mask, beta=args.kl_coef)
            adv, returns = gae_advantages(rewards, old_values, args.gamma, args.lam, mask)
            mu, sd = masked_mean(adv, mask), masked_mean((adv - masked_mean(adv, mask)) ** 2, mask).sqrt()
            adv = (adv - mu) / (sd + 1e-8) * mask
        gold = [task.gold_reward(p, t) for p, t in zip(prompts, texts)]

        # ---------------- PPO update ----------------
        policy.eval()  # dropout off: log-probs must match the old/reference policy exactly
        stats = []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(args.rollout_batch, generator=gen)
            for s in range(0, args.rollout_batch, args.minibatch):
                j = perm[s:s + args.minibatch]
                # trim right-side columns that are padding for every row in this minibatch
                T = int(attn[j].sum(0).nonzero().max()) + 1
                logp, values, m, logits = forward_policy(policy, value_head, ids[j, :T], attn[j, :T],
                                                         resp[j, :T], with_logits=args.ent_coef > 0)
                out = ppo_loss(logp, old_logp[j, :T - 1], adv[j, :T - 1], values, returns[j, :T - 1], m,
                               logits=logits, old_values=old_values[j, :T - 1], clip_eps=args.clip_eps,
                               vf_coef=args.vf_coef, ent_coef=args.ent_coef)
                opt.zero_grad()
                out["loss"].backward()
                clip_grad_norm(params, 1.0)
                opt.step()
                stats.append({k: float(v.detach()) for k, v in out.items()})

        resp_len = mask.sum(-1)
        rec = {"iter": it + 1, "rm_score": raw.mean().item(), "rm_score_norm": score.mean().item(),
               "gold": sum(gold) / len(gold), "kl": (kl.sum(-1)).mean().item(),
               "kl_k3": per_token_kl(old_logp, ref_logp, mask, "k3").sum(-1).mean().item(),
               "resp_len": resp_len.mean().item(), "eos_rate": ended.float().mean().item(),
               **{f"update_{k}": sum(s[k] for s in stats) / len(stats) for k in stats[0]}, "time": timer()}
        log["iters"].append(rec)
        print(f"it {it + 1}/{args.iterations} rm {rec['rm_score']:.3f} gold {rec['gold']:.3f} kl {rec['kl']:.3f} "
              f"len {rec['resp_len']:.1f} eos {rec['eos_rate']:.2f} clip {rec['update_clipfrac']:.3f} "
              f"approx_kl {rec['update_approx_kl']:.4f} vloss {rec['update_value_loss']:.3f} [{timer():.0f}s]")
        if (it + 1) % 10 == 0:
            print("   sample:", repr(prompts[0]), "->", repr(texts[0][:120]))
        if args.save_every and (it + 1) % args.save_every == 0 and it + 1 < args.iterations:
            save_lora(policy, f"{args.name}/it{it + 1}", {"method": "ppo"})

    log["train_seconds"] = timer()
    save_lora(policy, args.name, {"method": "ppo", "value_head": value_head.state_dict()})
    save_json(log, TRAINING_LOGS / f"{args.name}.json")
    print(f"saved {args.name} adapter ({timer():.0f}s)")


if __name__ == "__main__":
    main()
