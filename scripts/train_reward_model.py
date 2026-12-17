"""Stage 2: reward model = SFT backbone + LoRA + scalar head, Bradley-Terry loss.

python scripts/train_reward_model.py [--loss pairwise|bce]
"""
import argparse

import _bootstrap  # noqa: F401
import torch

from model import (count_trainable_params, iterate_minibatches, pairwise_accuracy, reward_head_forward,
                   reward_train_step, score_batch_with_reward)
from rlhf import task
from rlhf.data import pair_batch, split_pair_batch
from rlhf.lora import inject_lora, lora_state_dict
from rlhf.models import LORA_CFG, load_sft
from rlhf.optim import AdamW, WarmupLinear
from rlhf.utils import CKPT, TRAINING_LOGS, Timer, load_tokenizer, save_json, set_seed, setup_torch


@torch.no_grad()
def evaluate(backbone, head, tok, pairs):
    accs, margins = [], []
    for mb in iterate_minibatches(pairs, 32, shuffle=False):
        b = split_pair_batch(pair_batch(tok, mb))
        rc = reward_head_forward(backbone(b["chosen_input_ids"], attention_mask=b["chosen_attention_mask"]),
                                 b["chosen_attention_mask"], head.weight, head.bias)
        rr = reward_head_forward(backbone(b["rejected_input_ids"], attention_mask=b["rejected_attention_mask"]),
                                 b["rejected_attention_mask"], head.weight, head.bias)
        accs.append(pairwise_accuracy(rc, rr) * len(mb))
        margins.append((rc - rr).sum().item())
    return sum(accs) / len(pairs), sum(margins) / len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_pairs", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loss", choices=["pairwise", "bce"], default="pairwise")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_torch()
    set_seed(args.seed)

    tok = load_tokenizer()
    model = inject_lora(load_sft(), seed=args.seed, **LORA_CFG)
    head = torch.nn.Linear(model.config.n_embd, 1)
    torch.nn.init.normal_(head.weight, std=1.0 / (model.config.n_embd + 1) ** 0.5)
    torch.nn.init.zeros_(head.bias)

    def backbone(ids, attention_mask=None):
        return model.transformer(input_ids=ids, attention_mask=attention_mask).last_hidden_state
    backbone.train = model.train

    train_pairs = task.build_preference_pairs(args.num_pairs, seed=1)
    val_in = task.build_preference_pairs(200, seed=2)                            # train topics
    val_out = task.build_preference_pairs(200, seed=3, topics=task.EVAL_TOPICS)  # held-out topics
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = AdamW(params, lr=args.lr)
    total = args.epochs * (len(train_pairs) // args.batch_size)
    sched = WarmupLinear(opt, args.lr, 10, total)
    print(f"RM: {count_trainable_params(model)[0] / 1e6:.2f}M LoRA params + head, {total} steps, loss={args.loss}")

    log = {"args": vars(args), "steps": [], "val": []}
    timer, step = Timer(), 0
    for epoch in range(args.epochs):
        for mb in iterate_minibatches(train_pairs, args.batch_size, seed=args.seed + epoch, drop_last=True):
            out = reward_train_step(backbone, head, split_pair_batch(pair_batch(tok, mb)), opt, loss_type=args.loss)
            step += 1
            sched.step()
            log["steps"].append({"step": step, **out})
            if step % 10 == 0:
                print(f"step {step}/{total} loss {out['loss']:.4f} acc {out['accuracy']:.2f} margin {out['margin']:.2f} [{timer():.0f}s]")
            if step % 40 == 0 or step == total:
                model.eval()
                a_in, m_in = evaluate(backbone, head, tok, val_in)
                a_out, m_out = evaluate(backbone, head, tok, val_out)
                log["val"].append({"step": step, "acc_train_topics": a_in, "acc_heldout_topics": a_out,
                                   "margin_heldout": m_out})
                print(f"  val acc: train-topics {a_in:.3f}  held-out-topics {a_out:.3f}")
                model.train()

    model.eval()
    # Normalisation stats of the RM score on chosen+rejected responses, so PPO sees ~unit-scale rewards.
    bundle = {"model": model, "weight": head.weight.detach(), "bias": head.bias.detach()}
    sample = train_pairs[:256]
    s = torch.tensor(score_batch_with_reward(bundle, tok, [p["prompt"] for p in sample] * 2,
                                             [p["chosen"] for p in sample] + [p["rejected"] for p in sample]))
    norm = {"mean": s.mean().item(), "std": s.std().item()}
    log["norm"], log["train_seconds"] = norm, timer()
    name = "rm" if args.loss == "pairwise" else f"rm_{args.loss}"
    (CKPT / name).mkdir(parents=True, exist_ok=True)
    torch.save({"lora": lora_state_dict(model), "lora_cfg": LORA_CFG, "head": head.state_dict(), "norm": norm},
               CKPT / name / "adapter.pt")
    save_json(log, TRAINING_LOGS / f"{name}.json")
    print(f"saved RM ({timer():.0f}s); score norm {norm}")


if __name__ == "__main__":
    main()
