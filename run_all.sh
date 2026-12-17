#!/usr/bin/env bash
# Full pipeline on CPU. Checkpoints go to ./checkpoints (git-ignored), metrics to ./results.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
python scripts/train_sft.py
python scripts/train_reward_model.py
python scripts/train_ppo.py
python scripts/train_grpo.py
for m in dpo ipo kto orpo; do python scripts/train_preference.py --method "$m"; done
python scripts/evaluate.py
python scripts/plot.py
