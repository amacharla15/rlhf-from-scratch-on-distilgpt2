"""Stage 3b: direct preference optimisation on the same pairs the RM saw.

python scripts/train_preference.py --method dpo|ipo|kto|orpo|simpo

All methods train LoRA adapters on top of the frozen SFT model. For the
reference-based methods (DPO, IPO, KTO) the reference policy is the same
network with adapters disabled, and its log-probs are precomputed once.
"""
import argparse

import _bootstrap  # noqa: F401
import torch

from model import (batch_sequence_logprob, clip_grad_norm, dpo_loss, ipo_loss, iterate_minibatches,
                   kto_loss, orpo_loss, preference_reward_margins, simpo_loss)
from rlhf import task
from rlhf.data import pair_batch, response_batch
from rlhf.lora import adapters_disabled
from rlhf.models import new_lora_policy, save_lora
from rlhf.optim import AdamW, WarmupLinear
from rlhf.utils import TRAINING_LOGS, Timer, load_tokenizer, save_json, set_seed, setup_torch

DEFAULTS = {  # method: (lr, hyper-parameters)
    "dpo": (2e-4, {"beta": 0.1}),
    "ipo": (2e-4, {"tau": 0.1}),
    "kto": (2e-4, {"beta": 0.1, "lambda_d": 1.0, "lambda_u": 1.0}),
    "orpo": (2e-4, {"lam": 0.5}),
    "simpo": (2e-4, {"beta": 2.0, "gamma": 1.0}),
}
REFERENCE_BASED = {"dpo", "ipo", "kto"}


def seq_logps(model, b):
    """(sum logps, mean logps) of the response tokens for each row."""
    s = batch_sequence_logprob(model, b["input_ids"], b["attention_mask"], b["response_mask"])
    n = b["response_mask"][:, 1:].sum(-1).clamp(min=1)
    return s, s / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(DEFAULTS), required=True)
    ap.add_argument("--num_pairs", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hp", nargs="*", default=[], help="override hyper-params, e.g. beta=0.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="checkpoint/log name (default: method)")
    args = ap.parse_args()
    setup_torch()
    set_seed(args.seed)
    lr, hp = DEFAULTS[args.method]
    hp = dict(hp)
    for kv in args.hp:
        k, v = kv.split("=")
        hp[k] = float(v)
    lr = args.lr or lr
    name = args.name or args.method

    tok = load_tokenizer()
    policy = new_lora_policy(seed=args.seed)
    pairs = task.build_preference_pairs(args.num_pairs, seed=1)  # identical to the RM's training pairs
    for i, p in enumerate(pairs):
        p["idx"] = i

    timer = Timer()
    ref = None
    if args.method in REFERENCE_BASED:
        ref = torch.zeros(len(pairs), 2)
        with torch.no_grad(), adapters_disabled(policy):
            policy.eval()
            for mb in iterate_minibatches(pairs, 64, shuffle=False):
                b = pair_batch(tok, mb)
                s, _ = seq_logps(policy, b)
                idx = torch.tensor([p["idx"] for p in mb])
                ref[idx, 0], ref[idx, 1] = s[:len(mb)], s[len(mb):]
        print(f"precomputed reference log-probs in {timer():.0f}s")

    params = [p for p in policy.parameters() if p.requires_grad]
    opt = AdamW(params, lr=lr)
    total = args.epochs * (len(pairs) // args.batch_size)
    sched = WarmupLinear(opt, lr, 10, total)
    print(f"{args.method.upper()}: {total} steps, lr={lr}, hp={hp}")
    log = {"method": args.method, "lr": lr, "hp": hp, "args": vars(args), "steps": []}
    step = 0
    for epoch in range(args.epochs):
        for mb in iterate_minibatches(pairs, args.batch_size, seed=args.seed + epoch, drop_last=True):
            policy.eval()  # dropout off: log-probs must match the old/reference policy exactly
            n = len(mb)
            b = pair_batch(tok, mb)
            s, avg = seq_logps(policy, b)
            pc, pr, ac, ar = s[:n], s[n:], avg[:n], avg[n:]
            stats = {}
            if ref is not None:
                idx = torch.tensor([p["idx"] for p in mb])
                rc, rr = ref[idx, 0], ref[idx, 1]
                stats = preference_reward_margins(pc, pr, rc, rr, beta=hp.get("beta", 0.1))
            if args.method == "dpo":
                loss = dpo_loss(pc, pr, rc, rr, beta=hp["beta"])
            elif args.method == "ipo":
                loss = ipo_loss(pc, pr, rc, rr, tau=hp["tau"])
            elif args.method == "kto":
                # Unpaired: each chosen response is a "desirable" example, each rejected an
                # "undesirable" one. KL reference point from mismatched prompt/response pairs.
                prompts = [p["prompt"] for p in mb]
                responses = [p["chosen"] for p in mb]
                with torch.no_grad():
                    mm = response_batch(tok, prompts, responses[1:] + responses[:1])
                    kl_pol, _ = seq_logps(policy, mm)
                    with adapters_disabled(policy):
                        kl_ref, _ = seq_logps(policy, mm)
                    z0 = (kl_pol - kl_ref).mean().clamp(min=0)
                desirable = torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)])
                loss = kto_loss(torch.cat([pc, pr]), torch.cat([rc, rr]), desirable, z0,
                                beta=hp["beta"], lambda_d=hp["lambda_d"], lambda_u=hp["lambda_u"])
                stats["kl_ref_point"] = z0.item()
            elif args.method == "orpo":
                loss = orpo_loss(ac, ar, -ac, lam=hp["lam"])
            elif args.method == "simpo":
                loss = simpo_loss(ac, ar, beta=hp["beta"], gamma=hp["gamma"])
            opt.zero_grad()
            loss.backward()
            gnorm = clip_grad_norm(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            rec = {"step": step, "loss": loss.item(), "grad_norm": float(gnorm),
                   "avg_logp_chosen": ac.mean().item(), "avg_logp_rejected": ar.mean().item(),
                   "avg_logp_accuracy": (ac > ar).float().mean().item(), **stats}
            log["steps"].append(rec)
            if step % 10 == 0:
                extra = f" margin {stats['margin']:.3f} acc {stats['accuracy']:.2f}" if "margin" in stats else ""
                print(f"step {step}/{total} loss {rec['loss']:.4f} logp_c {rec['avg_logp_chosen']:.3f} "
                      f"logp_r {rec['avg_logp_rejected']:.3f}{extra} [{timer():.0f}s]")
    log["train_seconds"] = timer()
    save_lora(policy, name, {"method": args.method, "hp": hp})
    save_json(log, TRAINING_LOGS / f"{name}.json")
    print(f"saved {name} adapter ({timer():.0f}s)")


if __name__ == "__main__":
    main()
