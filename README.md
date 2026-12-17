# RLHF from Scratch on DistilGPT2

The full RLHF stack, written from tensor ops up and run end to end on `distilgpt2` (82M) on a 4-core CPU:
SFT → reward model → **PPO / GRPO** → DPO / IPO / KTO / ORPO → evaluation + streaming chat
(SimPO is implemented and unit-tested but was not trained).
The main study compares **GRPO against PPO** under matched compute and asks a question a learned
reward model can't answer about itself: *did the policy get better, or did it learn to fool the reward model?*

Built from the [Deep-ML project](https://www.deep-ml.com/) of the same name (65 steps, 8 parts), extended with GRPO
and an evaluation setup that can detect reward hacking.

![GRPO vs PPO](results/grpo_vs_ppo.png)

## Key findings

All numbers are on **72 held-out prompts whose topics never appear in any training stage**, greedy decoding.
"Gold" is a programmatic judge that stands in for the human (see [Setup](#setup)); **no model is ever trained on it.**

| method | seeds | gold ↑ | RM score (proxy) | KL to SFT (nats/response) | collapsed runs |
|---|---|---|---|---|---|
| SFT (start point) | 1 | 0.890 | 10.55 | 0 | – |
| **PPO** (value head + GAE) | 2 | **0.938** ± 0.000 | 11.90 | **1.9** ± 0.4 | 0 / 2 |
| **GRPO** (group-std-normalised advantages) | 3 | 0.747 ± 0.281 | **13.03** | 28.9 ± 9.3 | 1 / 3 |
| **Dr. GRPO** (mean-centred advantages) | 3 | 0.929 ± 0.022 | 11.90 | 2.6 ± 1.0 | 0 / 3 |
| GRPO, no KL penalty (β = 0) | 1 | 0.371 | 14.55 | 96.4 | 1 / 1 |
| GRPO, group size 8 | 1 | 0.350 | 13.76 | 31.8 | 1 / 1 |
| DPO (β = 0.1) | 1 | 0.672 | 10.24 | 128.6 | – |
| IPO (τ = 0.1) | 1 | 0.967 | 11.47 | **0.8** | – |
| KTO | 1 | **0.979** | 11.63 | 2.7 | – |
| ORPO | 1 | 0.892 | 11.17 | 1.3 | – |

(± = std over seeds. Full per-component table: [`results/eval_table.md`](results/eval_table.md).)

1. **Standard GRPO reward-hacked the learned reward model.** In one seed, and in both GRPO ablations
   (β = 0, G = 8), the RM score kept climbing while the gold reward collapsed from ~0.99 to 0.35. The policy
   learned that the RM over-rewards polite sign-offs and degenerated into
   `"Of course! Hope this helps! Hope this helps! Hope this helps! ..."` (no topic, no advice).
   Removing the KL penalty made it collapse **~10 iterations earlier**. A larger group (G = 8) did not prevent it.
2. **Even the GRPO runs that didn't collapse drifted ~10× further from the SFT policy than PPO** (21–23 vs 1.4–2.3
   nats) for the same gold reward. The drift is spent on repeated sign-offs that the RM likes and the gold judge's
   repetition penalty partly punishes. Proxy score up, true quality flat: over-optimisation in progress.
3. **Mean-centring instead of std-normalising the group advantage (Dr. GRPO, Liu et al. 2025) removed the collapse
   (0/3 seeds) and matched PPO's gold reward without a value network.** The mechanism this points to: once all G
   samples are good, the within-group std is tiny, so dividing by it inflates RM noise between near-identical
   responses into full-size advantages. *Caveat:* without std-scaling the advantages are also smaller on average,
   so Dr. GRPO takes smaller effective steps. The stability is not cleanly separated from a lower effective
   learning rate (an lr sweep would settle it; not done).
4. **The reward model is a good classifier and a bad optimisation target.** It reaches **93.5% pairwise accuracy** on
   held-out-topic preference pairs, yet over all policy-generated responses its rank correlation with the gold
   judge is **Spearman ρ = −0.05**. Accuracy on the preference distribution says little about accuracy on the
   distribution the policy drifts into.
5. **DPO overfit; IPO and KTO did not.** On these near-deterministic preferences DPO drove rejected log-probs to
   −10 nats/token, and the *chosen* responses' log-prob fell too (−0.48 → −1.6), giving KL 129 and gold 0.67. IPO,
   designed for exactly this failure (Azar et al. 2023), reached gold 0.967 at the lowest KL of any method (0.84).
   DPO was not tuned (β = 0.1, one epoch), so this is "DPO with defaults", not "DPO can't do it".

```
> How can I get better at pottery?                     (held-out topic, greedy)
[  sft] Great question! A good way to improve at pottery is to practice a little every day. Let me know if you have more questions.
[  ppo] Of course! A good way to improve at pottery is to practice a little every day. Hope this helps!
[ grpo] Of course! Hope this helps! Hope this helps! Hope this helps! Hope this helps! Hope this helps!
[drgrpo] Of course! A good way to improve at pottery is to practice a little every day. Hope this helps!
[  kto] Great question! A good way to improve at pottery is to practice a little every day. Hope this helps!
```

## Setup

**Why a synthetic task with a gold judge.** Without human raters, the usual shortcut is to report the reward
model's own scores, which cannot detect reward hacking. Here every response can also be scored by a hand-written
judge ([`rlhf/task.py`](rlhf/task.py)) that plays the human:

* **gold reward** ∈ [0, 1] = 0.30·relevance (mentions the asked topic) + 0.25·politeness + 0.25·helpfulness
  (contains advice) + 0.20·fluency (sane length, distinct-bigram ratio);
* preference pairs are labelled by the gold judge; **the reward model only ever sees those pairs**;
* RL optimises the *learned* RM; the gold judge is only used for evaluation (Gao et al. 2022 in miniature).

| stage | data | trained params | CPU time |
|---|---|---|---|
| SFT | 1.8k instruction/response pairs, **50% deliberately bad** (rude, off-topic, rambling, evasive) | all 82M | 7.2 min |
| Reward model | 2k gold-labelled pairs; SFT backbone + LoRA + scalar head, Bradley–Terry loss | 1.2M | 5.0 min |
| PPO / GRPO | 60 iterations × 32 rollouts (GRPO: 8 prompts × G = 4), max 32 new tokens | 1.2M LoRA (+769 value head for PPO) | ~9–10 min each |
| DPO / IPO / KTO / ORPO | the same 2k pairs the RM saw, 1 epoch | 1.2M LoRA | 8–14 min each |

Train topics (40) and evaluation topics (12) are disjoint, so relevance on the eval set requires copying the topic
from the prompt rather than memorising it. The SFT model already imitates the 50% of good demonstrations well
(gold 0.89), which leaves headroom to measure improvement and room to measure regressions.

**Matched comparison.** PPO and GRPO share the SFT init, LoRA config (r = 16 on all attention and MLP projections),
reward model, reward normalisation, prompt pool, rollout budget (32 responses/iteration), sampling temperature,
optimiser, lr (1e-4), clip ε = 0.2, 2 epochs per batch, and missing-EOS penalty. Differences are the method itself:
PPO folds a per-token KL (β = 0.05) into the reward and learns a value head for GAE (γ = 1, λ = 0.95). GRPO uses
group-standardised returns as the advantage of every token and a k3 KL term (β = 0.04) in the loss. The reference
policy is the same network with LoRA adapters switched off, so the reference costs no extra memory.

## What's implemented (and where)

Everything that affects learning is hand-written in [`model.py`](model.py). `transformers` is used only to load
the pretrained weights/tokenizer and run the transformer forward pass.

| Part | Steps in `model.py` |
|---|---|
| 1. Decoding | tokenizer/model loading, greedy, temperature, top-k, top-p (batched) |
| 2. SFT data | synthetic dataset, prompt template, tokenisation, label masking (-100), padding, length-based attention masks (correct when `pad == eos`), minibatching, splits |
| 3. SFT loop | shift, cross-entropy (logsumexp form), **AdamW** (matches `torch.optim.AdamW` to 1e-6), warmup/linear decay, global-norm clipping, token-weighted gradient accumulation (exactly equals the full-batch gradient) |
| 4. LoRA | ΔW = (α/r)·BA, adapter forward without materialising ΔW, Kaiming-A / zero-B init, freezing, param counting, merge-back; `rlhf/lora.py` wraps GPT-2's `Conv1D` layers |
| 5. Reward model | gold-labelled pairs, last-token reward head (left or right padding), Bradley–Terry and pointwise BCE losses, pairwise accuracy |
| 6. PPO | token/sequence log-probs, k1/k3 KL estimators, discounted returns, GAE, ratio, clipped surrogate, clipped value loss, entropy, combined PPO loss, KL-shaped per-token reward |
| 7. Preference optimisation | DPO (+ conservative label smoothing), IPO, KTO (with mismatched-pair KL reference point), ORPO, SimPO, implicit-reward diagnostics |
| 8. Eval & chat | held-out prompts, KV-cached batched sampler (left padding + explicit position ids), RM scoring, win rate, streaming token generator, stop sequences, chat |
| **GRPO extension** | `group_relative_advantages` (std-scaled or Dr. GRPO mean-centred), `grpo_loss` (clipped surrogate + k3 KL) |

**Tests** ([`tests/`](tests)): 42 tests, mostly against independent references: `F.cross_entropy`,
`torch.optim.AdamW`, `clip_grad_norm_`, `Categorical.entropy`, naive-loop returns and GAE, merged-vs-unmerged LoRA,
gradient accumulation vs full batch, and the KV-cached left-padded sampler vs full recomputation. A GitHub Actions
workflow (`.github/workflows/tests.yml`) runs them.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q              # ~30 s, mostly offline
./run_all.sh                     # SFT -> RM -> PPO -> GRPO -> DPO/IPO/KTO/ORPO -> eval -> plots (~1.5 h on 4 CPU cores)
```

Individual stages and ablations:

```bash
python scripts/train_grpo.py                          # GRPO (std-scaled)
python scripts/train_grpo.py --no_std_scale --name drgrpo
python scripts/train_grpo.py --beta 0 --name grpo_nokl
python scripts/train_grpo.py --prompts_per_iter 4 --group_size 8 --name grpo_g8
python scripts/train_preference.py --method ipo
python scripts/evaluate.py && python scripts/plot.py
```

Chat with several models side by side (streams tokens as they are sampled):

```bash
python scripts/chat.py --models sft ppo grpo drgrpo
```

The original Deep-ML smoke test still runs: `python scaffold.py` (uses `sshleifer/tiny-gpt2`, so its numbers are meaningless).

## Limitations (read before citing any number)

* **Toy task.** Responses are template-like and the gold judge is a keyword/heuristic scorer. The findings concern
  optimisation dynamics against a learned proxy, not chat quality.
* **Few seeds.** GRPO and Dr. GRPO: 3 seeds; PPO: 2; everything else: 1. "1/3 seeds collapsed" is a small-sample
  observation, and seeds 1–2 of GRPO were still drifting when training stopped at 60 iterations.
* **The Dr. GRPO confound** (smaller effective step size) is not separated out.
* **Offline methods were not tuned.** One hyper-parameter setting each; DPO in particular would likely do better with
  a larger β or early stopping.
* **Deep-ML step signatures** for the locked steps were inferred from `scaffold.py`; the site's hidden graders may
  expect different signatures.

## Layout

```
model.py            all 65 steps + GRPO extension (the from-scratch library)
rlhf/task.py        synthetic task, gold judge, dataset builders
rlhf/lora.py        LoRA modules for GPT-2 Conv1D, adapter on/off, merge
rlhf/optim.py       AdamW / warmup scheduler objects on top of model.py
rlhf/data.py        prompt/response tokenisation, pair batches
scripts/            train_sft, train_reward_model, train_ppo, train_grpo, train_preference, evaluate, plot, chat
results/            eval table, per-prompt scores, completions, training logs, figures
tests/              unit tests
```

## References

Ouyang et al. 2022 (InstructGPT) · Schulman et al. 2017 (PPO), 2016 (GAE) · Shao et al. 2024 (DeepSeekMath, GRPO) ·
Liu et al. 2025 (Understanding R1-Zero-Like Training / Dr. GRPO) · Gao et al. 2022 (Scaling Laws for Reward Model
Overoptimization) · Rafailov et al. 2023 (DPO) · Azar et al. 2023 (IPO) · Ethayarajh et al. 2024 (KTO) ·
Hong et al. 2024 (ORPO) · Meng et al. 2024 (SimPO) · Hu et al. 2021 (LoRA) · Loshchilov & Hutter 2019 (AdamW)
