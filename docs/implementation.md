# Implementation map

Everything that affects learning is hand-written in [`../model.py`](../model.py). Hugging Face `transformers` is used
only to load pretrained weights/tokenizer and run the transformer forward pass. Support modules live in
[`../rlhf/`](../rlhf) and the training/evaluation entry points in [`../scripts/`](../scripts).

`model.py` is organised as the 65 numbered steps of Deep-ML's *RLHF from Scratch on DistilGPT2* project
(`# Step N - name` markers), followed by extensions that are not part of that project.

## Core pipeline (Deep-ML project structure)

| Part | Steps | Functions |
|---|---|---|
| 1. Model setup & decoding | 1–8 | `load_distilgpt2_tokenizer`, `load_distilgpt2_model`, `set_pad_token_to_eos`, `generate_and_decode`, `greedy_decode`, `sample_with_temperature`, `top_k_filter`, `top_p_filter` (batched; always keeps the top token) |
| 2. SFT data pipeline | 9–19 | `build_synthetic_instruction_dataset`, `format_example`, `apply_template`, `tokenize_example`, `build_labels`, `mask_prompt_labels`, `pad_batch`, `make_attention_mask`, `collate_lm_batch` (length-based masks, correct when `pad == eos`), `iterate_minibatches`, `train_val_split` |
| 3. SFT training loop | 20–27 | `shift_logits_and_labels`, `cross_entropy_loss` (logsumexp form), `adamw_update` (decoupled weight decay), `linear_warmup_schedule`, `clip_grad_norm`, `accumulate_gradients` (token-weighted, equals the full-batch gradient), `sft_train_step`, `evaluate_loss` |
| 4. LoRA | 28–33 | `lora_delta`, `lora_linear_forward` (never materialises ΔW), `init_lora_weights` (Kaiming A, zero B), `freeze_base_params`, `count_trainable_params`, `merge_lora` |
| 5. Reward modeling | 34–40 | `build_synthetic_preference_dataset`, `format_preference`, `reward_head_forward` (last real token, left or right padding), `pairwise_reward_loss` (Bradley–Terry), `reward_bce_loss` (pointwise), `pairwise_accuracy`, `reward_train_step` |
| 6. PPO | 41–51 | `sequence_logprob`, `per_token_kl` (k1/k3), `compute_returns`, `gae_advantages`, `policy_ratio`, `clipped_surrogate`, `value_function_loss` (optionally clipped), `entropy_bonus`, `ppo_loss`, `kl_penalized_reward`, `batch_sequence_logprob` |
| 7. Preference optimisation | 52–58 | `dpo_ref_logratios`, `dpo_loss` (+ conservative label smoothing), `ipo_loss`, `kto_loss`, `orpo_loss`, `simpo_loss`, `preference_reward_margins` |
| 8. Evaluation & chat | 59–65 | `build_eval_prompt_set`, `generate_completions`, `score_with_reward`, `win_rate`, `stream_tokens`, `apply_stop_tokens`, `chat` |

Helpers outside the numbered steps: `sample_next_token` (batched sampler), `generate_ids` (KV-cached batched
generation with left padding and explicit position ids), `token_logprobs`, `masked_mean`, `lm_loss`,
`score_batch_with_reward`.

## Extensions beyond the course project

| Component | Where | Notes |
|---|---|---|
| GRPO | `model.group_relative_advantages`, `model.grpo_loss`, `scripts/train_grpo.py` | group-standardised sequence advantages, clipped surrogate, k3 KL term in the loss |
| Dr. GRPO variant | `group_relative_advantages(..., scale=False)`, `--no_std_scale` | mean-centred advantages (Liu et al. 2025) |
| Gold-judge evaluation | `rlhf/task.py`, `scripts/evaluate.py` | programmatic reward never used for training; detects reward hacking |
| Matched PPO/GRPO harness | `scripts/train_ppo.py`, `scripts/train_grpo.py` | shared RM, prompts, rollout budget, LoRA config; intermediate checkpoints |
| LoRA modules for GPT-2 | `rlhf/lora.py` | wraps `Conv1D`; adapters can be switched off so the reference policy costs no extra memory |
| From-scratch optimiser objects | `rlhf/optim.py` | `AdamW` and warmup schedule built on steps 22–23 |

## Tests

[`../tests/`](../tests) holds 42 tests, mostly against independent references: `F.cross_entropy`,
`torch.optim.AdamW` (to 1e-6), `clip_grad_norm_`, `Categorical.entropy`, naive-loop discounted returns and GAE,
merged vs. unmerged LoRA, gradient accumulation vs. full batch, and the KV-cached left-padded sampler vs. full
recomputation. Run with `python -m pytest -q`.

## Course provenance

The step signatures for the course's locked steps were inferred from the project harness
([`../coursework/scaffold.py`](../coursework/scaffold.py)); Deep-ML's hidden graders may expect different
signatures. The harness still runs: `python coursework/scaffold.py`.
