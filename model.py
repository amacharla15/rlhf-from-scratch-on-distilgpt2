"""
RLHF from Scratch on DistilGPT2

Assembled from step-by-step solutions (Deep-ML project, 65 steps / 8 parts).
Every training-critical primitive (loss, optimizer, schedule, clipping, LoRA,
reward losses, PPO, DPO-family losses, sampling) is implemented here by hand
on top of raw tensor ops. Hugging Face `transformers` is only used to load the
pretrained distilgpt2 weights / tokenizer and run the transformer forward pass.

Conventions used throughout
---------------------------
* Prompt template:  "### Instruction:\n{prompt}\n\n### Response:\n{response}"
* Labels use -100 for positions that must not contribute to the loss.
* "logps" means summed log-probabilities of the *response* tokens of a sequence
  unless a name says `avg` (mean per response token).
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from rlhf import task as _task

IGNORE_INDEX = -100


# =============================================================================
# Part 1 - Model Setup and Decoding Strategies
# =============================================================================

# Step 1 - load_distilgpt2_tokenizer
from transformers import AutoTokenizer
def load_distilgpt2_tokenizer(model_name="sshleifer/tiny-gpt2"):
    # Load the Hugging Face tokenizer for the given model name.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer

# Step 2 - load_distilgpt2_model
from transformers import AutoModelForCausalLM
def load_distilgpt2_model(model_name="sshleifer/tiny-gpt2"):
    # Load a causal LM by name and return it in eval mode.
    # "Causal" means the model predicts each token only from previous tokens.
    causal_LM = AutoModelForCausalLM.from_pretrained(model_name)
    causal_LM.eval()
    return causal_LM

# Step 3 - set_pad_token_to_eos
def set_pad_token_to_eos(tokenizer):
    # GPT-2 has no pad token; reuse EOS. Attention masks must therefore be
    # built from sequence lengths, not by comparing ids to pad_id (see step 17).
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

# Step 4 - generate_and_decode
def generate_and_decode(model, tokenizer, prompt, max_new_tokens=8):
    # Tokenize prompt, generate a continuation greedily, decode and return it.
    tokenized_inputs = tokenizer(prompt, return_tensors="pt")
    generated_output = model.generate(**tokenized_inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(generated_output[0], skip_special_tokens=True)
    return text

# Step 5 - greedy_decode
def greedy_decode(logits):
    """Return the argmax token id from a single-row logits vector."""
    temp = logits.argmax()
    return int(temp)

# Step 6 - sample_with_temperature
def sample_with_temperature(logits, temperature, generator=None):
    # Rescale logits by temperature, softmax, and sample one token id.
    # temperature -> 0 is the greedy limit; handle it exactly instead of
    # dividing by zero.
    if temperature <= 0:
        return greedy_decode(logits)
    scaled_logits = logits / temperature
    ans = torch.softmax(scaled_logits, dim=-1)
    res = torch.multinomial(ans, 1, generator=generator)
    return res.item()

# Step 7 - top_k_filter
def top_k_filter(logits, k):
    """Keep the k largest logits (along the last dim) and set the rest to -inf.

    k <= 0 means "no filtering" (the Hugging Face convention).
    """
    if k <= 0:
        return logits
    actual_k = min(k, logits.shape[-1])
    topk = torch.topk(logits, k=actual_k, dim=-1)
    result = torch.full_like(logits, float("-inf"))
    result.scatter_(dim=-1, index=topk.indices, src=topk.values)
    return result

# Step 8 - top_p_filter
def top_p_filter(logits, p):
    """Nucleus filtering: keep the smallest set of tokens whose cumulative
    probability reaches p, mask the rest to -inf. Works on (V,) or (B, V).

    A token is kept if the probability mass strictly *before* it (in sorted
    order) is < p. The most likely token is always kept, so p=0 degrades to
    greedy instead of masking everything (which would make sampling NaN).
    """
    logits = torch.as_tensor(logits, dtype=torch.float32)
    normal = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(normal, descending=True, dim=-1)
    cum_values = torch.cumsum(sorted_probs, dim=-1)
    remove_sorted = (cum_values - sorted_probs) >= p
    remove_sorted[..., 0] = False
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_indices, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def sample_next_token(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    """Batched sampler built from steps 5-8. logits: (B, V) -> token ids (B,)."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    if top_k and top_k > 0:
        logits = top_k_filter(logits, top_k)
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


# =============================================================================
# Part 2 - SFT Data Pipeline
# =============================================================================

PROMPT_TEMPLATE = "### Instruction:\n{prompt}\n\n### Response:\n"


def format_prompt(prompt):
    """The model input at inference time: template up to the response slot."""
    return PROMPT_TEMPLATE.format(prompt=prompt)

# Step 9 - build_synthetic_instruction_dataset
def build_synthetic_instruction_dataset(num_examples=200, seed=0, good_fraction=0.5):
    """In-memory list of {'prompt', 'response'} dicts for SFT.

    Responses are deliberately mixed quality (see rlhf/task.py): SFT on
    unfiltered demonstrations, which preference optimisation then improves.
    """
    data = _task.build_sft_examples(num_examples, seed=seed, good_fraction=good_fraction)
    return [{"prompt": d["prompt"], "response": d["response"]} for d in data]

# Step 10 - format_example
def format_example(example):
    # Render {'prompt','response'} into one training string with role markers.
    return format_prompt(example["prompt"]) + example["response"]

# Step 11 - apply_template
def apply_template(examples):
    # Apply format_example to each item and return the list of strings.
    return [format_example(ex) for ex in examples]

# Step 12 - tokenize_example
def tokenize_example(tokenizer, text, max_length=64):
    # Encode `text` with truncation at max_length, no padding, return list[int].
    tokenized_inputs = tokenizer(text, truncation=True, max_length=max_length, padding=False)
    return tokenized_inputs["input_ids"]

# Step 13 - build_labels
def build_labels(input_ids):
    # A fresh list equal to input_ids; the shift happens in the loss (step 20).
    labels = list(input_ids)
    return labels

# Step 14 - mask_prompt_labels
def mask_prompt_labels(labels, prompt_length):
    # Replace the first prompt_length entries of labels with -100 so the loss
    # only trains on the response.
    n = len(labels)
    labels_copy = list(labels)
    t = min(prompt_length, n)
    for i in range(0, t):
        labels_copy[i] = IGNORE_INDEX
    return labels_copy

# Step 15 - pad_batch
def pad_batch(sequences, pad_id):
    # Right-pad a list of token id sequences to the longest length using pad_id.
    sequences_dup = [list(s) for s in sequences]
    longest_length = max((len(s) for s in sequences_dup), default=0)
    for s in sequences_dup:
        s.extend([pad_id] * (longest_length - len(s)))
    return sequences_dup

# Step 16 - make_attention_mask
def make_attention_mask(padded_ids, pad_id):
    # 0/1 mask with 1 where token != pad_id else 0.
    # NOTE: when pad_id == eos_id this also masks genuine EOS tokens; the
    # training code uses length-based masks instead (collate_lm_batch).
    return [[1 if tok != pad_id else 0 for tok in row] for row in padded_ids]

# Step 17 - collate_lm_batch
def collate_lm_batch(examples, pad_id):
    """List of {'input_ids', 'labels'(optional)} -> dict of padded LongTensors.

    input_ids are right-padded with pad_id, labels with -100, and the
    attention mask comes from the true lengths (robust to pad_id == eos_id).
    """
    ids = [list(ex["input_ids"]) for ex in examples]
    labels = [list(ex.get("labels", ex["input_ids"])) for ex in examples]
    lengths = [len(x) for x in ids]
    T = max(lengths)
    input_ids = torch.tensor(pad_batch(ids, pad_id), dtype=torch.long)
    label_t = torch.tensor(pad_batch(labels, IGNORE_INDEX), dtype=torch.long)
    attention_mask = (torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]).long()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": label_t}

# Step 18 - iterate_minibatches
def iterate_minibatches(examples, batch_size, seed=0, shuffle=True, drop_last=False):
    """Yield lists of examples of size batch_size (deterministic given seed)."""
    order = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        if drop_last and len(chunk) < batch_size:
            break
        yield [examples[i] for i in chunk]

# Step 19 - train_val_split
def train_val_split(data, val_ratio=0.1, seed=0):
    """Shuffle deterministically and split into (train, val).

    Keeps at least one example on each side when len(data) >= 2.
    """
    data = list(data)
    random.Random(seed).shuffle(data)
    n_val = int(round(len(data) * val_ratio))
    if len(data) >= 2:
        n_val = min(max(n_val, 1), len(data) - 1)
    return data[n_val:], data[:n_val]


# =============================================================================
# Part 3 - SFT Training Loop
# =============================================================================

# Step 20 - shift_logits_and_labels
def shift_logits_and_labels(logits, labels):
    """Align position t's logits with token t+1: drop last logit, first label."""
    return logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()

# Step 21 - cross_entropy_loss
def cross_entropy_loss(logits, labels, ignore_index=IGNORE_INDEX, reduction="mean"):
    """Token-level cross entropy from scratch: logsumexp(z) - z_y.

    logits: (..., V), labels: (...). Positions equal to ignore_index are
    excluded; 'mean' averages over the remaining tokens (0 if there are none).
    """
    V = logits.shape[-1]
    logits = logits.reshape(-1, V).float()
    labels = labels.reshape(-1)
    valid = labels != ignore_index
    safe = labels.clamp(min=0)
    nll = torch.logsumexp(logits, dim=-1) - logits.gather(-1, safe[:, None]).squeeze(-1)
    nll = nll * valid
    if reduction == "sum":
        return nll.sum()
    if reduction == "none":
        return nll
    return nll.sum() / valid.sum().clamp(min=1)

# Step 22 - adamw_update
def adamw_update(param, grad, m, v, step, lr=1e-3, beta1=0.9, beta2=0.999,
                 eps=1e-8, weight_decay=0.01):
    """One AdamW step (Loshchilov & Hutter), functional. Returns (param, m, v).

    `step` is 1-based. Weight decay is decoupled: applied to the weights
    directly, not through the gradient. Works for torch tensors or numpy.
    """
    param = param * (1 - lr * weight_decay)
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad * grad
    m_hat = m / (1 - beta1 ** step)
    v_hat = v / (1 - beta2 ** step)
    param = param - lr * m_hat / (v_hat ** 0.5 + eps)
    return param, m, v

# Step 23 - linear_warmup_schedule
def linear_warmup_schedule(step, warmup_steps, total_steps, base_lr):
    """LR at 0-based `step`: linear warmup from 0, then linear decay to 0."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    remaining = max(0, total_steps - step)
    return base_lr * remaining / max(1, total_steps - warmup_steps)

# Step 24 - clip_grad_norm
def clip_grad_norm(parameters, max_norm, eps=1e-6):
    """Scale all gradients in place so their global L2 norm <= max_norm.

    Returns the norm *before* clipping (useful for logging).
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    total_norm = torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads))
    coef = max_norm / (total_norm + eps)
    if coef < 1:
        for g in grads:
            g.mul_(coef)
    return total_norm


def lm_loss(model, batch, reduction="mean"):
    """Shifted next-token loss of a causal LM on a collated batch."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    shifted_logits, shifted_labels = shift_logits_and_labels(logits, batch["labels"])
    return cross_entropy_loss(shifted_logits, shifted_labels, reduction=reduction)


def _num_target_tokens(batch):
    return int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())

# Step 25 - accumulate_gradients
def accumulate_gradients(model, micro_batches):
    """Backprop several micro-batches into .grad without stepping.

    Each micro-batch loss is weighted by its share of target tokens, so the
    accumulated gradient equals the gradient of the token-mean loss over the
    union of the micro-batches (exactly what one big batch would give).
    Returns the token-mean loss as a float.
    """
    total = sum(_num_target_tokens(mb) for mb in micro_batches)
    acc = 0.0
    for mb in micro_batches:
        loss_sum = lm_loss(model, mb, reduction="sum")
        (loss_sum / max(total, 1)).backward()
        acc += loss_sum.item()
    return acc / max(total, 1)

# Step 26 - sft_train_step
def sft_train_step(model, batch, optimizer, max_grad_norm=1.0, micro_batch_size=None):
    """One optimizer step of SFT. Returns the loss as a float.

    If micro_batch_size is set, the batch is split and gradients accumulated.
    """
    model.train()
    optimizer.zero_grad()
    if micro_batch_size and micro_batch_size < batch["input_ids"].shape[0]:
        n = batch["input_ids"].shape[0]
        micro = [{k: v[i:i + micro_batch_size] for k, v in batch.items()}
                 for i in range(0, n, micro_batch_size)]
        loss = accumulate_gradients(model, micro)
    else:
        loss_t = lm_loss(model, batch)
        loss_t.backward()
        loss = loss_t.item()
    params = [p for g in optimizer.param_groups for p in g["params"]]
    if max_grad_norm is not None:
        clip_grad_norm(params, max_grad_norm)
    optimizer.step()
    return loss

# Step 27 - evaluate_loss
@torch.no_grad()
def evaluate_loss(model, batches):
    """Token-weighted mean loss over an iterable of collated batches."""
    model.eval()
    total, count = 0.0, 0
    for b in batches:
        total += lm_loss(model, b, reduction="sum").item()
        count += _num_target_tokens(b)
    return total / max(count, 1)


# =============================================================================
# Part 4 - LoRA Adapters  (W: (out, in) nn.Linear convention; A: (r, in), B: (out, r))
# =============================================================================

# Step 28 - lora_delta
def lora_delta(A, B, alpha, r):
    """Low-rank weight update  dW = (alpha / r) * B @ A,  shape (out, in)."""
    return (alpha / r) * (B @ A)

# Step 29 - lora_linear_forward
def lora_linear_forward(x, W, b, A, B, alpha, r, dropout_p=0.0, training=False):
    """y = x W^T + b + (alpha/r) * dropout(x) A^T B^T.

    Never materialises dW: the adapter path costs O(r * (in + out)) per token.
    """
    y = x @ W.T
    if b is not None:
        y = y + b
    x_d = F.dropout(x, p=dropout_p, training=training) if dropout_p > 0 else x
    return y + (alpha / r) * ((x_d @ A.T) @ B.T)

# Step 30 - init_lora_weights
def init_lora_weights(in_features, out_features, r, seed=None, dtype=torch.float32):
    """A ~ Kaiming-uniform (as nn.Linear / PEFT), B = 0.

    B = 0 makes the adapted layer exactly equal to the base layer at init, so
    fine-tuning starts from the pretrained function.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    bound = 1.0 / math.sqrt(in_features)  # kaiming_uniform_(a=sqrt(5)) bound
    A = (torch.rand(r, in_features, generator=g, dtype=dtype) * 2 - 1) * bound
    B = torch.zeros(out_features, r, dtype=dtype)
    return A, B

# Step 31 - freeze_base_params
def freeze_base_params(model, trainable_keywords=("lora_",)):
    """Freeze every parameter whose name contains none of trainable_keywords."""
    for name, p in model.named_parameters():
        p.requires_grad = any(k in name for k in trainable_keywords)
    return model

# Step 32 - count_trainable_params
def count_trainable_params(model):
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

# Step 33 - merge_lora
def merge_lora(W, A, B, alpha, r):
    """Fold the adapter into the base weight: W' = W + (alpha/r) B A."""
    return W + lora_delta(A, B, alpha, r)


# =============================================================================
# Part 5 - Reward Modeling
# =============================================================================

# Step 34 - build_synthetic_preference_dataset
def build_synthetic_preference_dataset(num_examples=200, seed=0):
    """List of {'prompt', 'chosen', 'rejected'} labelled by the gold judge."""
    pairs = _task.build_preference_pairs(num_examples, seed=seed)
    return [{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]}
            for p in pairs]

# Step 35 - format_preference
def format_preference(example):
    """Render a preference triple into (chosen_text, rejected_text)."""
    chosen = format_example({"prompt": example["prompt"], "response": example["chosen"]})
    rejected = format_example({"prompt": example["prompt"], "response": example["rejected"]})
    return chosen, rejected

# Step 36 - reward_head_forward
def reward_head_forward(hidden_states, attention_mask, weight, bias=None):
    """Scalar reward per sequence from the hidden state of its last real token.

    hidden_states: (B, T, H); attention_mask: (B, T); weight: (1, H) or (H,).
    The last real token is found from the mask, so left or right padding both
    work. Returns (B,).
    """
    T = attention_mask.shape[1]
    pos = torch.arange(T, device=attention_mask.device)[None, :] * attention_mask.long()
    last = pos.argmax(dim=-1)
    h = hidden_states[torch.arange(hidden_states.shape[0]), last]
    r = h @ weight.reshape(-1).to(h.dtype)
    if bias is not None:
        r = r + bias.reshape(())
    return r

# Step 37 - pairwise_reward_loss
def pairwise_reward_loss(r_chosen, r_rejected, margin=0.0):
    """Bradley-Terry loss:  -log sigmoid(r_c - r_r - margin)."""
    return -F.logsigmoid(r_chosen - r_rejected - margin).mean()

# Step 38 - reward_bce_loss
def reward_bce_loss(r_chosen, r_rejected):
    """Pointwise alternative: classify chosen as 1 and rejected as 0.

    BCE-with-logits written out: y=1 -> softplus(-z), y=0 -> softplus(z).
    Unlike the pairwise loss it also pins the absolute reward scale.
    """
    return 0.5 * (F.softplus(-r_chosen).mean() + F.softplus(r_rejected).mean())

# Step 39 - pairwise_accuracy
def pairwise_accuracy(r_chosen, r_rejected):
    """Fraction of pairs where the chosen response gets the higher reward."""
    return (r_chosen > r_rejected).float().mean().item()

# Step 40 - reward_train_step
def reward_train_step(backbone, reward_head, batch, optimizer, max_grad_norm=1.0,
                      loss_type="pairwise"):
    """One RM update. `backbone(ids, attention_mask=...)` must return (B, T, H).

    Chosen and rejected sequences go through the backbone in one concatenated
    forward pass. Returns {'loss', 'accuracy', 'margin'}.
    """
    if hasattr(backbone, "train"):
        backbone.train()
    optimizer.zero_grad()
    Bc = batch["chosen_input_ids"].shape[0]
    Tc, Tr = batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1]
    T = max(Tc, Tr)
    pad = lambda x, v: F.pad(x, (0, T - x.shape[1]), value=v)
    ids = torch.cat([pad(batch["chosen_input_ids"], 0), pad(batch["rejected_input_ids"], 0)])
    mask = torch.cat([pad(batch["chosen_attention_mask"], 0), pad(batch["rejected_attention_mask"], 0)])
    hidden = backbone(ids, attention_mask=mask)
    rewards = reward_head_forward(hidden, mask, reward_head.weight, reward_head.bias)
    rc, rr = rewards[:Bc], rewards[Bc:]
    loss = pairwise_reward_loss(rc, rr) if loss_type == "pairwise" else reward_bce_loss(rc, rr)
    loss.backward()
    params = [p for g in optimizer.param_groups for p in g["params"]]
    if max_grad_norm is not None:
        clip_grad_norm(params, max_grad_norm)
    optimizer.step()
    return {"loss": loss.item(), "accuracy": pairwise_accuracy(rc.detach(), rr.detach()),
            "margin": (rc - rr).mean().item()}


# =============================================================================
# Part 6 - PPO-Based RLHF   (per-token tensors are (B, T) with a 0/1 mask)
# =============================================================================

def token_logprobs(logits, labels):
    """log p(labels[t] | logits[t]) for aligned (B, T, V) / (B, T) -> (B, T)."""
    logits = logits.float()
    return logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)

# Step 41 - sequence_logprob
def sequence_logprob(logits, labels, mask=None, average=False):
    """Sum (or mean) of token log-probs per sequence. Inputs must be aligned
    (use shift_logits_and_labels first). Returns (B,)."""
    lp = token_logprobs(logits, labels.clamp(min=0))
    if mask is None:
        mask = (labels != IGNORE_INDEX)
    mask = mask.to(lp.dtype)
    total = (lp * mask).sum(-1)
    return total / mask.sum(-1).clamp(min=1) if average else total

# Step 42 - per_token_kl
def per_token_kl(logp, ref_logp, mask=None, estimator="k1"):
    """Per-token KL(pi || ref) estimate from sampled-token log-probs.

    k1: logp - ref_logp (unbiased, can be negative; what the PPO reward uses).
    k3: exp(r) - r - 1 with r = ref_logp - logp (unbiased, always >= 0;
        lower variance, used for monitoring / GRPO-style penalties).
    """
    if estimator == "k1":
        kl = logp - ref_logp
    elif estimator == "k3":
        r = ref_logp - logp
        kl = torch.exp(r) - r - 1
    else:
        raise ValueError(estimator)
    return kl * mask if mask is not None else kl

# Step 43 - compute_returns
def compute_returns(rewards, gamma=1.0):
    """Discounted reward-to-go G_t = r_t + gamma * G_{t+1} along the last dim."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[..., 0])
    for t in reversed(range(rewards.shape[-1])):
        running = rewards[..., t] + gamma * running
        returns[..., t] = running
    return returns

# Step 44 - gae_advantages
def gae_advantages(rewards, values, gamma=1.0, lam=0.95, mask=None):
    """Generalized Advantage Estimation (Schulman et al. 2016).

    delta_t = r_t + gamma * V_{t+1} - V_t,  A_t = delta_t + gamma*lam*A_{t+1}.
    V after the last valid token is 0 (episode ends). Returns (advantages,
    returns) with returns = advantages + values (the value-function target).
    """
    if mask is None:
        mask = torch.ones_like(rewards)
    values = values * mask
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[..., 0])
    T = rewards.shape[-1]
    for t in reversed(range(T)):
        next_v = values[..., t + 1] if t + 1 < T else torch.zeros_like(last)
        delta = rewards[..., t] + gamma * next_v - values[..., t]
        last = (delta + gamma * lam * last) * mask[..., t]
        adv[..., t] = last
    return adv, adv + values

# Step 45 - policy_ratio
def policy_ratio(new_logp, old_logp):
    """pi_new(a|s) / pi_old(a|s) computed in log space."""
    return torch.exp(new_logp - old_logp)


def masked_mean(x, mask=None):
    if mask is None:
        return x.mean()
    mask = mask.to(x.dtype)
    return (x * mask).sum() / mask.sum().clamp(min=1)

# Step 46 - clipped_surrogate
def clipped_surrogate(ratio, advantages, clip_eps=0.2, mask=None):
    """PPO-clip policy loss (to minimise): -E[min(rA, clip(r, 1-e, 1+e)A)]."""
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    return -masked_mean(torch.min(unclipped, clipped), mask)

# Step 47 - value_function_loss
def value_function_loss(values, returns, old_values=None, clip_eps=None, mask=None):
    """0.5 * (V - G)^2, optionally with PPO-style value clipping around old_values."""
    loss = (values - returns) ** 2
    if old_values is not None and clip_eps is not None:
        v_clip = old_values + torch.clamp(values - old_values, -clip_eps, clip_eps)
        loss = torch.max(loss, (v_clip - returns) ** 2)
    return 0.5 * masked_mean(loss, mask)

# Step 48 - entropy_bonus
def entropy_bonus(logits, mask=None):
    """Mean per-token entropy H = logsumexp(z) - sum softmax(z) * z."""
    logits = logits.float()
    p = torch.softmax(logits, dim=-1)
    ent = torch.logsumexp(logits, dim=-1) - (p * logits).sum(-1)
    return masked_mean(ent, mask)

# Step 49 - ppo_loss
def ppo_loss(new_logp, old_logp, advantages, values, returns, mask, logits=None,
             old_values=None, clip_eps=0.2, vf_coef=0.1, ent_coef=0.0, vf_clip=0.2):
    """Combined PPO objective: policy_clip + vf_coef * value - ent_coef * entropy.

    Returns a dict with the scalar 'loss' plus diagnostics (approx_kl, clipfrac).
    """
    ratio = policy_ratio(new_logp, old_logp)
    pg = clipped_surrogate(ratio, advantages, clip_eps, mask)
    vf = value_function_loss(values, returns, old_values, vf_clip, mask)
    ent = entropy_bonus(logits, mask) if logits is not None else torch.tensor(0.0)
    loss = pg + vf_coef * vf - ent_coef * ent
    with torch.no_grad():
        log_r = new_logp - old_logp
        approx_kl = masked_mean((torch.exp(log_r) - 1) - log_r, mask)
        clipfrac = masked_mean(((ratio - 1).abs() > clip_eps).float(), mask)
    return {"loss": loss, "policy_loss": pg.detach(), "value_loss": vf.detach(),
            "entropy": ent.detach(), "approx_kl": approx_kl, "clipfrac": clipfrac}

# Step 50 - kl_penalized_reward
def kl_penalized_reward(score, logp, ref_logp, mask, beta=0.05):
    """InstructGPT-style per-token reward:
        r_t = -beta * (log pi(a_t) - log ref(a_t))   for every response token
        r_T += score                                  on the last response token
    Returns (rewards (B, T), kl (B, T))."""
    kl = per_token_kl(logp, ref_logp, mask, "k1")
    rewards = -beta * kl
    T = mask.shape[1]
    pos = torch.arange(T, device=mask.device)[None, :] * mask.long()
    last = pos.argmax(-1)
    rewards = rewards.clone()
    rewards[torch.arange(mask.shape[0]), last] += score.to(rewards.dtype)
    return rewards * mask, kl

# Step 51 - batch_sequence_logprob
def batch_sequence_logprob(model, input_ids, attention_mask, response_mask, average=False,
                           return_token_logps=False):
    """Log-prob of the response part of each sequence under `model`.

    response_mask (B, T) is 1 on response tokens. Position ids are derived
    from the attention mask so left-padded batches are handled correctly.
    Returns (B,) sums (or means), plus the (B, T-1) token log-probs if asked.
    """
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=input_ids, attention_mask=attention_mask,
                   position_ids=position_ids).logits[:, :-1]
    labels = input_ids[:, 1:]
    mask = response_mask[:, 1:].to(torch.float32)
    tok = token_logprobs(logits, labels) * mask
    seq = tok.sum(-1)
    if average:
        seq = seq / mask.sum(-1).clamp(min=1)
    return (seq, tok) if return_token_logps else seq



# --- Extension (not one of the 65 Deep-ML steps): GRPO ----------------------

def group_relative_advantages(rewards, group_size, scale=True, eps=1e-6):
    """GRPO advantages (Shao et al. 2024): rewards (B,) laid out as consecutive
    groups of `group_size` samples of the same prompt; each sample's advantage
    is its reward standardised within its own group. Replaces the value head.

    scale=False only mean-centres (the "Dr. GRPO" variant, Liu et al. 2025):
    dividing by a tiny within-group std amplifies small reward-model noise
    between near-identical responses into full-size advantages."""
    r = rewards.reshape(-1, group_size)
    adv = r - r.mean(-1, keepdim=True)
    if scale:
        adv = adv / (r.std(-1, keepdim=True) + eps)
    return adv.reshape(-1)


def grpo_loss(new_logp, old_logp, ref_logp, advantages, mask, clip_eps=0.2, beta=0.04):
    """GRPO objective (to minimise), per-token, masked mean:
        -min(r A, clip(r) A) + beta * KL_k3(pi || ref)
    advantages: (B,) sequence-level, broadcast to every response token.
    The KL is a loss term here, not folded into the reward as in PPO."""
    adv = advantages[:, None].expand_as(new_logp)
    pg = clipped_surrogate(policy_ratio(new_logp, old_logp), adv, clip_eps, mask)
    kl = masked_mean(per_token_kl(new_logp, ref_logp, None, "k3"), mask)
    return {"loss": pg + beta * kl, "policy_loss": pg.detach(), "kl": kl.detach()}

# =============================================================================
# Part 7 - Preference Optimization Alternatives
#   pc/pr = policy logps of chosen/rejected, rc/rr = reference logps (B,)
# =============================================================================

# Step 52 - dpo_ref_logratios
def dpo_ref_logratios(pc, pr, rc, rr):
    """h = (log pi(y_w) - log pi(y_l)) - (log ref(y_w) - log ref(y_l)).

    How much more the policy prefers the chosen response than the reference
    does. Every reference-based loss below is a function of h.
    """
    return (pc - pr) - (rc - rr)

# Step 53 - dpo_loss
def dpo_loss(pc, pr, rc, rr, beta=0.1, label_smoothing=0.0):
    """DPO (Rafailov et al. 2023): -log sigmoid(beta * h).
    label_smoothing > 0 gives conservative DPO (robust to flipped labels)."""
    h = dpo_ref_logratios(pc, pr, rc, rr)
    loss = -(1 - label_smoothing) * F.logsigmoid(beta * h) - label_smoothing * F.logsigmoid(-beta * h)
    return loss.mean()

# Step 54 - ipo_loss
def ipo_loss(pc, pr, rc, rr, tau=0.1):
    """IPO (Azar et al. 2023): (h - 1/(2 tau))^2.

    Regresses h to a finite target instead of pushing it to infinity, so it
    does not overfit deterministic preferences the way DPO can.
    """
    h = dpo_ref_logratios(pc, pr, rc, rr)
    return ((h - 1.0 / (2 * tau)) ** 2).mean()

# Step 55 - kto_loss
def kto_loss(policy_logps, ref_logps, desirable, kl_ref_point, beta=0.1,
             lambda_d=1.0, lambda_u=1.0):
    """KTO (Ethayarajh et al. 2024): unpaired, prospect-theory loss.

    policy_logps/ref_logps: (B,) for single responses; desirable: (B,) bool.
    kl_ref_point: scalar estimate of KL(pi || ref) (computed on mismatched
    prompt/response pairs), clamped at 0 and treated as a constant.
        desirable:   lambda_d * (1 - sigmoid(beta * (r - z0)))
        undesirable: lambda_u * (1 - sigmoid(beta * (z0 - r)))
    """
    z0 = torch.as_tensor(kl_ref_point, dtype=policy_logps.dtype).clamp(min=0).detach()
    r = policy_logps - ref_logps
    desirable = desirable.bool()
    loss_d = lambda_d * (1 - torch.sigmoid(beta * (r - z0)))
    loss_u = lambda_u * (1 - torch.sigmoid(beta * (z0 - r)))
    return torch.where(desirable, loss_d, loss_u).mean()

# Step 56 - orpo_loss
def orpo_loss(chosen_avg_logps, rejected_avg_logps, chosen_nll, lam=0.1):
    """ORPO (Hong et al. 2024): reference-free; SFT loss + odds-ratio penalty.

    log odds(y) = log p - log(1 - p) with p = exp(mean token logp).
    loss = NLL(chosen) - lam * log sigmoid(log odds(y_w) - log odds(y_l)).
    """
    def log_odds(lp):
        lp = lp.clamp(max=-1e-6)
        return lp - torch.log1p(-torch.exp(lp))
    ratio = log_odds(chosen_avg_logps) - log_odds(rejected_avg_logps)
    or_term = -F.logsigmoid(ratio)
    return (chosen_nll + lam * or_term).mean()

# Step 57 - simpo_loss
def simpo_loss(chosen_avg_logps, rejected_avg_logps, beta=2.0, gamma=1.0):
    """SimPO (Meng et al. 2024): reference-free, length-normalised:
    -log sigmoid(beta * (avg_logp_w - avg_logp_l) - gamma)."""
    return -F.logsigmoid(beta * (chosen_avg_logps - rejected_avg_logps) - gamma).mean()

# Step 58 - preference_reward_margins
def preference_reward_margins(pc, pr, rc, rr, beta=0.1):
    """DPO implicit rewards beta*log(pi/ref) for chosen and rejected, plus the
    standard training diagnostics: mean margin and reward accuracy."""
    chosen_r = beta * (pc - rc)
    rejected_r = beta * (pr - rr)
    return {"chosen_reward": chosen_r.detach().mean().item(),
            "rejected_reward": rejected_r.detach().mean().item(),
            "margin": (chosen_r - rejected_r).detach().mean().item(),
            "accuracy": pairwise_accuracy(chosen_r.detach(), rejected_r.detach())}


# =============================================================================
# Part 8 - Evaluation and Chat Interface
# =============================================================================

# Step 59 - build_eval_prompt_set
def build_eval_prompt_set():
    """Held-out instructions: topics never seen in SFT / RM / RL training."""
    return _task.build_eval_prompts()



def _cached_forward(model, input_ids, attention_mask, position_ids=None, cache=None):
    """One forward pass with a KV cache; returns (last-position logits, cache).

    transformers >= 5.x renamed `past_key_values` to `cache`; support both.
    """
    import inspect
    if not hasattr(model, "_cache_kw"):
        params = inspect.signature(model.forward).parameters
        model._cache_kw = "cache" if "cache" in params else "past_key_values"
    kwargs = {model._cache_kw: cache} if cache is not None else {}
    out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                use_cache=True, **kwargs)
    new_cache = out.get("cache", None) if hasattr(out, "get") else None
    if new_cache is None:
        new_cache = out.past_key_values
    return out.logits[:, -1, :], new_cache

@torch.no_grad()
def generate_ids(model, input_ids, attention_mask, max_new_tokens=32, temperature=0.0,
                 top_k=0, top_p=1.0, eos_token_id=None, generator=None):
    """Batched autoregressive sampling with a KV cache, using our own sampler.

    Expects LEFT-padded inputs. Returns (new_tokens (B, N), new_mask (B, N));
    new_mask is 1 for generated tokens up to and including the first EOS.
    """
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    logits, past = _cached_forward(model, input_ids, attention_mask, position_ids)
    next_pos = position_ids[:, -1:] + 1
    B = input_ids.shape[0]
    finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
    toks, masks = [], []
    for _ in range(max_new_tokens):
        nxt = sample_next_token(logits, temperature, top_k, top_p, generator)
        if eos_token_id is not None:
            nxt = torch.where(finished, torch.full_like(nxt, eos_token_id), nxt)
        toks.append(nxt)
        masks.append((~finished).long())
        if eos_token_id is not None:
            finished = finished | (nxt == eos_token_id)
            if bool(finished.all()):
                break
        attention_mask = torch.cat([attention_mask, torch.ones_like(attention_mask[:, :1])], dim=1)
        logits, past = _cached_forward(model, nxt[:, None], attention_mask, next_pos, past)
        next_pos = next_pos + 1
    return torch.stack(toks, dim=1), torch.stack(masks, dim=1)


def encode_prompts_left_padded(tokenizer, texts):
    """Tokenize already-formatted prompt strings with left padding."""
    ids = [tokenizer(t)["input_ids"] for t in texts]
    T = max(len(x) for x in ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.tensor([[pad] * (T - len(x)) + x for x in ids], dtype=torch.long)
    mask = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in ids], dtype=torch.long)
    return input_ids, mask

# Step 60 - generate_completions
def generate_completions(model, tokenizer, prompts, max_new_tokens=32, temperature=0.0,
                         top_k=0, top_p=1.0, batch_size=16, seed=0):
    """Response text for each raw instruction (template applied internally).
    Default is greedy decoding (temperature=0) for reproducible evaluation."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = [format_prompt(p) for p in prompts[i:i + batch_size]]
        ids, mask = encode_prompts_left_padded(tokenizer, chunk)
        new, new_mask = generate_ids(model, ids, mask, max_new_tokens, temperature, top_k, top_p,
                                     tokenizer.eos_token_id, g)
        for row, m in zip(new, new_mask):
            text = tokenizer.decode(row[m.bool()], skip_special_tokens=True)
            outs.append(apply_stop_tokens(text, [_task.STOP_SEQUENCE]).strip())
    return outs


@torch.no_grad()
def score_batch_with_reward(reward_bundle, tokenizer, prompts, completions, batch_size=32):
    """Batched version of step 61. Returns a list of floats."""
    model = reward_bundle["model"]
    model.eval()
    body = getattr(model, "transformer", None)
    scores = []
    for i in range(0, len(prompts), batch_size):
        texts = [format_prompt(p) + c for p, c in zip(prompts[i:i + batch_size], completions[i:i + batch_size])]
        ids = [tokenizer(t)["input_ids"] + [tokenizer.eos_token_id] for t in texts]
        batch = collate_lm_batch([{"input_ids": x} for x in ids], tokenizer.eos_token_id)
        if body is not None:  # skip the 50k-way LM head: we only need hidden states
            hidden = body(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        else:
            hidden = model(batch["input_ids"], attention_mask=batch["attention_mask"],
                           output_hidden_states=True).hidden_states[-1]
        r = reward_head_forward(hidden, batch["attention_mask"], reward_bundle["weight"], reward_bundle.get("bias"))
        scores.extend(r.float().tolist())
    return scores

# Step 61 - score_with_reward
def score_with_reward(reward_bundle, tokenizer, prompt, completion):
    """Reward-model score for one (prompt, completion).
    reward_bundle = {'model': causal LM, 'weight': (1,H), 'bias': (1,)}."""
    return score_batch_with_reward(reward_bundle, tokenizer, [prompt], [completion])[0]

# Step 62 - win_rate
def win_rate(scores_a, scores_b, tie_value=0.5):
    """Fraction of prompts where A beats B; ties count tie_value."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) == 0:
        return float("nan")
    wins = (a > b).sum() + tie_value * np.isclose(a, b).sum()
    return float(wins / len(a))

# Step 63 - stream_tokens
@torch.no_grad()
def stream_tokens(model, tokenizer, prompt_text, max_new_tokens=48, temperature=0.7,
                  top_k=50, top_p=0.95, seed=None):
    """Generator yielding decoded text increments as tokens are sampled.

    Decodes the cumulative token list and yields the new suffix, so tokens
    that split a multi-byte character are emitted only once complete.
    """
    model.eval()
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = torch.tensor([tokenizer(prompt_text)["input_ids"]])
    mask = torch.ones_like(ids)
    logits, past = _cached_forward(model, ids, mask)
    generated, emitted = [], ""
    pos = ids.shape[1]
    for _ in range(max_new_tokens):
        nxt = sample_next_token(logits, temperature, top_k, top_p, g)
        tok = int(nxt[0])
        if tok == tokenizer.eos_token_id:
            break
        generated.append(tok)
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if not text.endswith("\ufffd") and len(text) > len(emitted):
            yield text[len(emitted):]
            emitted = text
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        logits, past = _cached_forward(model, nxt[:, None], mask, torch.tensor([[pos]]), past)
        pos += 1

# Step 64 - apply_stop_tokens
def apply_stop_tokens(text, stop_sequences):
    """Cut text at the earliest occurrence of any stop sequence."""
    cut = len(text)
    for s in stop_sequences or []:
        if s:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
    return text[:cut]

# Step 65 - chat
def chat(model, tokenizer, message, system_prompt=None, max_new_tokens=48, temperature=0.7,
         top_k=50, top_p=0.95, on_token=None, seed=None):
    """Single-turn chat: template the message, stream a reply, stop at '###'.

    If on_token is given it receives each text increment as it is produced
    (for live printing). Returns the final cleaned reply string.
    """
    prompt_text = (system_prompt.strip() + "\n\n" if system_prompt else "") + format_prompt(message)
    stops = [_task.STOP_SEQUENCE, "\n\n"]
    reply = ""
    for piece in stream_tokens(model, tokenizer, prompt_text, max_new_tokens, temperature,
                               top_k, top_p, seed):
        reply += piece
        cut = apply_stop_tokens(reply, stops)
        if len(cut) < len(reply):
            if on_token is not None and len(cut) > len(reply) - len(piece):
                on_token(cut[len(reply) - len(piece):])
            reply = cut
            break
        if on_token is not None:
            on_token(piece)
    return reply.strip()
