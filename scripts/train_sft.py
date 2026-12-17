"""Stage 1: supervised fine-tuning of distilgpt2 (full fine-tune, from-scratch optimizer/loss).

python scripts/train_sft.py
"""
import argparse

import _bootstrap  # noqa: F401

from model import (build_synthetic_instruction_dataset, count_trainable_params, evaluate_loss,
                   iterate_minibatches, sft_train_step, train_val_split)
from rlhf.data import sft_batch
from rlhf.models import sft_path
from rlhf.optim import AdamW, WarmupLinear
from rlhf.utils import BASE_MODEL, TRAINING_LOGS, Timer, load_model, load_tokenizer, save_json, set_seed, setup_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_examples", type=int, default=2000)
    ap.add_argument("--good_fraction", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--micro_batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max_length", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_torch()
    set_seed(args.seed)

    tok = load_tokenizer()
    model = load_model(BASE_MODEL)
    data = build_synthetic_instruction_dataset(args.num_examples, seed=args.seed, good_fraction=args.good_fraction)
    train, val = train_val_split(data, val_ratio=0.1, seed=args.seed)
    val_batches = [sft_batch(tok, mb, args.max_length) for mb in iterate_minibatches(val, 32, shuffle=False)]

    total = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = WarmupLinear(opt, args.lr, args.warmup, total)
    trainable, n_params = count_trainable_params(model)
    print(f"SFT: {len(train)} train / {len(val)} val examples, {total} steps, {trainable/1e6:.1f}M/{n_params/1e6:.1f}M trainable")

    log = {"args": vars(args), "steps": [], "val": [{"step": 0, "loss": evaluate_loss(model, val_batches)}]}
    print(f"step 0 val_loss {log['val'][0]['loss']:.4f}")
    timer, step = Timer(), 0
    for epoch in range(args.epochs):
        for mb in iterate_minibatches(train, args.batch_size, seed=args.seed + epoch, drop_last=True):
            loss = sft_train_step(model, sft_batch(tok, mb, args.max_length), opt,
                                  max_grad_norm=1.0, micro_batch_size=args.micro_batch_size)
            step += 1
            log["steps"].append({"step": step, "loss": loss, "lr": sched.lr})
            sched.step()
            if step % 10 == 0:
                print(f"step {step}/{total} loss {loss:.4f} lr {log['steps'][-1]['lr']:.2e} [{timer():.0f}s]")
            if step % 25 == 0 or step == total:
                v = evaluate_loss(model, val_batches)
                log["val"].append({"step": step, "loss": v})
                print(f"  val_loss {v:.4f}")
    log["train_seconds"] = timer()
    model.save_pretrained(sft_path())
    tok.save_pretrained(sft_path())
    save_json(log, TRAINING_LOGS / "sft.json")
    print(f"saved SFT model to {sft_path()} ({timer():.0f}s)")


if __name__ == "__main__":
    main()
