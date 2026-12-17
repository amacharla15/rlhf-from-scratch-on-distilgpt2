"""Minimal streaming chat; compare aligned vs unaligned models side by side.

python scripts/chat.py --models sft dpo            # interactive
python scripts/chat.py --models base sft ppo dpo --once "How can I get better at pottery?"
"""
import argparse
import sys

import _bootstrap  # noqa: F401

from model import chat
from rlhf.models import load_policy
from rlhf.utils import load_tokenizer, setup_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["sft", "dpo"])
    ap.add_argument("--once", default=None, help="single message, then exit")
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_torch()
    tok = load_tokenizer()
    models = {n: load_policy(n).eval() for n in args.models}

    def respond(msg):
        for n, m in models.items():
            sys.stdout.write(f"[{n:>5}] ")
            sys.stdout.flush()
            chat(m, tok, msg, system_prompt=args.system, max_new_tokens=args.max_new_tokens,
                 temperature=args.temperature, seed=args.seed,
                 on_token=lambda s: (sys.stdout.write(s), sys.stdout.flush()))
            sys.stdout.write("\n")
        sys.stdout.write("\n")

    if args.once:
        print(f"> {args.once}")
        respond(args.once)
        return
    print(f"Chatting with {', '.join(models)}. Ctrl-D to quit.")
    while True:
        try:
            msg = input("> ").strip()
        except EOFError:
            break
        if msg:
            respond(msg)


if __name__ == "__main__":
    main()
