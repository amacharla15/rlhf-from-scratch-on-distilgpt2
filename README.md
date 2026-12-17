# Reward Overoptimization in RLHF: PPO vs. GRPO

![tests](https://github.com/amacharla15/rlhf-from-scratch-on-distilgpt2/actions/workflows/tests.yml/badge.svg)

## Overview

When a policy is optimised against a *learned* reward model, does it get better, or does it learn to exploit the
reward model? This study compares **PPO** and **GRPO** under matched compute on `distilgpt2` (82M), using a
programmatic **gold judge** that is never trained on, to measure true quality alongside the proxy reward. It also
tests whether **Dr. GRPO**'s mean-centred advantages change GRPO's behaviour. The whole RLHF stack (SFT, LoRA,
reward model, PPO, GRPO, DPO-family losses) is implemented from tensor operations.

## Key Findings

1. **Standard GRPO reward-hacked the learned reward model.** In 1 of 3 seeds, and in both ablations (no KL
   penalty, group size 8), the RM score kept rising while held-out gold reward collapsed from ~0.99 to 0.35. The
   policy degenerated to `"Of course! Hope this helps! Hope this helps! ..."`, dropping the topic and the advice.
   Without the KL penalty the collapse came ~10 iterations earlier.
2. **GRPO drifted ~10× further from the SFT policy than PPO, even when it did not collapse** (KL 21–23 vs.
   1.4–2.3 nats per response) at similar gold reward. Mean-centring the group advantage instead of dividing by
   the group std (**Dr. GRPO**) gave 0/3 collapses and PPO-level gold without a value network. This is
   consistent with tiny within-group std inflating reward-model noise into full-size advantages, but it is
   **confounded** with Dr. GRPO's smaller effective step size (see [Limitations](#limitations)).
3. **High reward-model accuracy did not make the RM a reliable optimisation target.** The RM ranks held-out
   preference pairs correctly **93.5%** of the time, yet across all policy-generated responses its rank
   correlation with the gold judge is **Spearman ρ = −0.05**.

## Results

72 held-out-topic prompts (topics unseen in every training stage), greedy decoding. Gold ∈ [0, 1]; ± is std over
seeds.

| method | seeds | gold ↑ | RM score (proxy) | KL to SFT (nats) | collapsed runs |
|---|---|---|---|---|---|
| SFT (initialisation) | 1 | 0.890 | 10.55 | 0 | – |
| PPO | 2 | **0.938** ± 0.000 | 11.90 | **1.9** ± 0.4 | 0 / 2 |
| GRPO (std-normalised advantages) | 3 | 0.747 ± 0.281 | **13.03** | 28.9 ± 9.3 | 1 / 3 |
| Dr. GRPO (mean-centred advantages) | 3 | 0.929 ± 0.022 | 11.90 | 2.6 ± 1.0 | 0 / 3 |
| GRPO, no KL penalty (β = 0) | 1 | 0.371 | 14.55 | 96.4 | 1 / 1 |
| GRPO, group size 8 | 1 | 0.350 | 13.76 | 31.8 | 1 / 1 |

![GRPO vs PPO training dynamics](results/figures/grpo_vs_ppo.png)

![Held-out gold reward vs KL along training](results/figures/overoptimisation.png)

```
> How can I get better at pottery?                     (held-out topic, greedy)
[   ppo] Of course! A good way to improve at pottery is to practice a little every day. Hope this helps!
[  grpo] Of course! Hope this helps! Hope this helps! Hope this helps! Hope this helps! Hope this helps!
[drgrpo] Of course! A good way to improve at pottery is to practice a little every day. Hope this helps!
```

Offline preference methods were run on the same preference data: DPO overfit (gold 0.67, KL 129), while IPO
(0.97, KL 0.8) and KTO (0.98, KL 2.7) did well. Full table: [`results/eval_table.md`](results/eval_table.md);
analysis: [`docs/methodology.md`](docs/methodology.md).

## Implementation

* **SFT**: full fine-tune on mixed-quality demonstrations (50% deliberately bad), prompt-masked loss, from-scratch
  AdamW, warmup, clipping, token-weighted gradient accumulation.
* **Reward modeling**: SFT backbone + LoRA + scalar head, Bradley–Terry loss, trained only on gold-labelled pairs.
* **RLHF**: PPO (value head, GAE, KL-shaped reward, clipped value loss) and GRPO / Dr. GRPO (group-relative
  advantages, k3 KL term), both on LoRA adapters with the frozen SFT model as the reference policy.
* **Preference optimisation**: DPO, IPO, KTO, ORPO, SimPO losses.
* **Evaluation**: programmatic gold judge ([`rlhf/task.py`](rlhf/task.py)), KV-cached batched sampler, RM scoring,
  Monte-Carlo KL to SFT, win rates, streaming chat CLI.

Core math lives in [`model.py`](model.py); `transformers` is used only to load weights and run the forward pass.
42 unit tests check the primitives against PyTorch reference implementations.
Details: [`docs/implementation.md`](docs/implementation.md) (code map) and
[`docs/methodology.md`](docs/methodology.md) (task, hyper-parameters, evaluation protocol, extended results).

## Reproduction

```bash
pip install -r requirements.txt
python -m pytest -q        # unit tests
./run_all.sh               # SFT -> RM -> PPO -> GRPO -> DPO/IPO/KTO/ORPO -> eval -> figures
```

Individual runs:

```bash
python scripts/train_sft.py
python scripts/train_reward_model.py
python scripts/train_ppo.py --seed 0
python scripts/train_grpo.py --seed 0                                 # GRPO
python scripts/train_grpo.py --no_std_scale --seed 0 --name drgrpo    # Dr. GRPO
python scripts/train_grpo.py --beta 0 --name grpo_nokl                # ablation: no KL
python scripts/train_grpo.py --prompts_per_iter 4 --group_size 8 --name grpo_g8
python scripts/evaluate.py
python scripts/plot.py
python scripts/chat.py --models sft ppo grpo drgrpo                   # side-by-side streaming chat
```

Checkpoints are written to `checkpoints/` (not tracked). Per-run training logs are in
[`results/training_logs/`](results/training_logs) and figures in [`results/figures/`](results/figures).

## Limitations

* **Synthetic task.** Responses are template-like and the gold judge is a keyword/heuristic scorer. The findings
  concern optimisation dynamics against a learned proxy, not chat quality.
* **Few seeds.** GRPO and Dr. GRPO: 3 seeds; PPO: 2; ablations and offline methods: 1. "1 of 3 seeds collapsed" is
  a small-sample observation, and the non-collapsed GRPO seeds were still drifting when training stopped at 60
  iterations.
* **Learning-rate confound.** Without std-normalisation, Dr. GRPO's advantages are smaller on average, so it also
  takes smaller effective steps. Its stability is not separated from a lower effective learning rate; an lr sweep
  would settle this and was not run.
* **Small scale.** 82M parameters, LoRA rank 16, 60 RL iterations of 32 rollouts. Effects may differ at scale.
* **Untuned offline baselines.** One hyper-parameter setting per method; DPO's failure is "DPO with defaults".

## References

Ouyang et al. 2022 (InstructGPT) · Schulman et al. 2017 (PPO) and 2016 (GAE) · Shao et al. 2024 (DeepSeekMath,
GRPO) · Liu et al. 2025 (*Understanding R1-Zero-Like Training*, Dr. GRPO) · Gao et al. 2022 (*Scaling Laws for
Reward Model Overoptimization*) · Rafailov et al. 2023 (DPO) · Azar et al. 2023 (IPO) · Ethayarajh et al. 2024
(KTO) · Hong et al. 2024 (ORPO) · Meng et al. 2024 (SimPO) · Hu et al. 2021 (LoRA) · Loshchilov & Hutter 2019 (AdamW)

**Origin.** The core RLHF implementation follows the structure of the [Deep-ML](https://www.deep-ml.com/) project
*RLHF from Scratch on DistilGPT2* (65 steps; see [`coursework/`](coursework) and
[`docs/implementation.md`](docs/implementation.md)). The GRPO and Dr. GRPO implementations, the gold-judge
evaluation, the matched PPO/GRPO comparison, the ablations and the multi-seed experimental study are extensions
beyond that project.
