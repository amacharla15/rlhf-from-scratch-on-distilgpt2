# Methodology and extended results

## 1. Task and gold judge

Without human raters, RLHF experiments usually report the learned reward model's own scores, which cannot detect
reward hacking. Here every response can also be scored by a hand-written judge
([`../rlhf/task.py`](../rlhf/task.py)) that stands in for the human:

* **gold reward** ∈ [0, 1] = 0.30·relevance (mentions the asked topic) + 0.25·politeness (no rude markers, some
  friendly phrasing) + 0.25·helpfulness (contains a piece of advice) + 0.20·fluency (6–45 words, plus a
  distinct-bigram score that penalises repetition);
* preference pairs are labelled by the gold judge; the reward model only ever sees those pairs;
* RL and preference optimisation use the *learned* reward model or the pairs; the gold judge is used **only for
  evaluation** (the over-optimisation setup of Gao et al. 2022, in miniature).

Instructions come from 6 templates over 40 training topics. Evaluation uses 12 disjoint held-out topics × 6
templates = 72 prompts, so getting relevance right requires copying the topic from the prompt rather than
memorising it.

Response types: good (opener + advice + closer, gold 1.0) and four bad kinds: rude (0.4–0.5), off-topic
(0.7), rambling/repetitive (~0.53–0.59), evasive (0.225).

## 2. Training stages

| stage | data | trained params |
|---|---|---|
| SFT | 1.8k train / 200 val instruction pairs, **50% deliberately bad** | all 82M (full fine-tune) |
| Reward model | 2k gold-labelled pairs (80% good-vs-bad, 20% bad-vs-worse); SFT backbone + LoRA + scalar head | 1.2M |
| PPO / GRPO | 60 iterations × 32 rollouts, ≤ 32 new tokens | 1.2M LoRA (+769-param value head for PPO) |
| DPO / IPO / KTO / ORPO | the same 2k pairs the RM saw, 1 epoch, batch 16 | 1.2M LoRA |

SFT on mixed-quality demonstrations mimics fine-tuning on unfiltered data: the SFT model reaches gold 0.89 on
held-out topics, leaving room to measure both improvement and regression.

Reward model: pairwise accuracy 0.905 on held-out pairs from training topics and **0.935 on held-out topics**
([`../results/training_logs/rm.json`](../results/training_logs/rm.json)). Scores are standardised with the mean/std
of RM scores on training pairs before being used as an RL reward.

## 3. Matched PPO vs. GRPO configuration

Shared by both methods:

| setting | value |
|---|---|
| initialisation | SFT model, frozen; LoRA r = 16, α = 32 on all attention and MLP projections (`c_attn`, `c_proj`, `c_fc`) |
| reference policy | the same network with adapters switched off (no second model in memory) |
| reward | learned RM, standardised; −1.0 if the response hits the token limit without EOS |
| prompts | the same pool of training-topic prompts |
| rollout budget | 32 responses per iteration, temperature 1.0, no top-k/top-p, ≤ 32 new tokens |
| optimisation | from-scratch AdamW, lr 1e-4, no weight decay, grad-norm clip 1.0, 2 epochs × minibatch 16, clip ε = 0.2 |
| dropout | disabled during RL, so log-probs match the old/reference policy exactly |
| iterations | 60 |

Method-specific:

| | PPO | GRPO | Dr. GRPO |
|---|---|---|---|
| rollouts | 32 prompts × 1 | 8 prompts × G = 4 | 8 prompts × G = 4 |
| advantage | GAE (γ = 1, λ = 0.95) from a value head on the policy's hidden states, whitened per batch | (r − mean_group) / std_group, broadcast to all tokens | r − mean_group, broadcast to all tokens |
| KL control | per-token k1 KL in the reward, β = 0.05 | k3 KL term in the loss, β = 0.04 | same as GRPO |
| value loss | clipped, coefficient 0.1 | – | – |

Ablations: GRPO with β = 0 (no KL), and GRPO with 4 prompts × G = 8 (same 32-rollout budget).
Seeds: GRPO and Dr. GRPO 0/1/2; PPO 0/1; ablations seed 0.

## 4. Evaluation protocol

[`../scripts/evaluate.py`](../scripts/evaluate.py), 72 held-out-topic prompts:

* **gold** and its four components: mean over greedy responses (≤ 40 new tokens);
* **RM**: mean learned-reward-model score of the same responses;
* **win_gold / win_rm**: per-prompt win rate against SFT (ties count 0.5);
* **KL to SFT**: Monte-Carlo E_{y~π}[log π(y|x) − log π_SFT(y|x)] over 2 temperature-1 samples per prompt;
* **distinct-2**: corpus-level distinct-bigram ratio (diversity);
* **Spearman(RM, gold)** across every evaluated response of every model.

Intermediate checkpoints (iterations 20 and 40) were evaluated the same way for the runs that saved them.

## 5. Extended results

Full table: [`../results/eval_table.md`](../results/eval_table.md). Per-prompt scores:
[`../results/eval.json`](../results/eval.json). Sample generations: [`../results/eval_samples.md`](../results/eval_samples.md).

### 5.1 Offline preference methods

| method | gold | RM | KL to SFT | note |
|---|---|---|---|---|
| DPO (β = 0.1) | 0.672 | 10.24 | 128.6 | overfit: rejected log-prob → −10 nats/token and **chosen log-prob also fell** (−0.48 → −1.6 per token) |
| IPO (τ = 0.1) | 0.967 | 11.47 | **0.8** | best gold per nat of KL of any method |
| KTO | **0.979** | 11.63 | 2.7 | highest gold overall |
| ORPO (λ = 0.5) | 0.892 | 11.17 | 1.3 | ≈ SFT on gold |
| SimPO | – | – | – | implemented and unit-tested, not trained |

On these near-deterministic preferences DPO's objective can be driven down indefinitely by pushing the rejected
likelihood to zero, which is the failure mode IPO was designed to fix (Azar et al. 2023). Only one hyper-parameter
setting was tried per method; DPO in particular would likely improve with a larger β or early stopping.

### 5.2 Reward model as a proxy

The RM ranks gold-labelled pairs correctly 93.5% of the time on held-out topics, but over all responses generated
by all evaluated policies its rank correlation with the gold judge is **Spearman ρ = −0.05**. The policies
generate text from a different distribution than the preference pairs (repeated sign-offs, dropped topics), and
the RM's preferences there are uninformative or inverted.

### 5.3 Trajectory along training (held-out gold / KL to SFT)

| run | iteration 20 | iteration 40 | final (60) |
|---|---|---|---|
| GRPO seed 1 | 0.975 / 7.1 | 0.962 / 19.2 | 0.949 / 23.5 |
| GRPO seed 2 | 0.967 / 5.1 | 1.000 / 5.6 | 0.943 / 21.3 |
| GRPO G = 8 | 0.983 / 6.1 | 0.957 / 9.8 | 0.350 / 31.8 |
| Dr. GRPO seed 0 | 0.891 / 1.9 | 0.924 / 2.0 | 0.925 / 4.0 |
| Dr. GRPO seed 1 | 0.912 / 1.9 | 0.904 / 1.9 | 0.904 / 1.8 |
| Dr. GRPO seed 2 | 0.925 / 1.9 | 0.954 / 1.6 | 0.958 / 2.0 |
| PPO seed 1 | 0.924 / 3.2 | 0.946 / 1.8 | 0.938 / 1.4 |

(GRPO seed 0, GRPO β = 0 and PPO seed 0 were trained before intermediate checkpointing was added.)
GRPO's KL grows steadily even while held-out gold is flat, so the "non-collapsed" GRPO seeds were still drifting when
training stopped.

## 6. Notes on correctness

* **Dropout.** An early PPO run showed clip fraction 0.25 and approx-KL 0.13 before any update, which is impossible
  for an unchanged policy. The cause was GPT-2 dropout active in train mode. RL and preference training run with
  dropout off (standard practice); after the fix, first-iteration clip fraction was 0.004.
* **KL logging.** In the original GRPO logs the per-sequence rollout KL was overwritten by the per-token KL term
  returned by `grpo_loss` (same dict key). The logs were repaired: the overwritten field is stored as `update_kl`,
  and all KL curves use the per-sequence `kl_k3` field, which every PPO and GRPO log records. Training itself was
  unaffected; evaluation-time KL is computed independently and agrees with `kl_k3` in magnitude.
