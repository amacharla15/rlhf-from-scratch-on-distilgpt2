"""
RLHF from Scratch on DistilGPT2

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_distilgpt2_tokenizer
from transformers import AutoTokenizer
def load_distilgpt2_tokenizer(model_name="sshleifer/tiny-gpt2"):
    # TODO: load and return the Hugging Face tokenizer for the given model name.
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    return tokenizer

# Step 2 - load_distilgpt2_model
from transformers import AutoModelForCausalLM
def load_distilgpt2_model(model_name="sshleifer/tiny-gpt2"):
    # TODO: load a causal LM by name and return it in eval mode
    # causal means model predicts tokens only from its previous tokens
    causal_LM=AutoModelForCausalLM.from_pretrained(model_name)
    causal_LM.eval()
    return causal_LM

# Step 3 - set_pad_token_to_eos
def set_pad_token_to_eos(tokenizer):
    # TODO: assign tokenizer.pad_token = tokenizer.eos_token and return the tokenizer
    tokenizer.pad_token=tokenizer.eos_token
    return tokenizer

# Step 4 - generate_and_decode
def generate_and_decode(model, tokenizer, prompt, max_new_tokens=8):
    # TODO: tokenize prompt, generate continuation greedily, decode and return as a string
    tokenized_inputs=tokenizer(prompt,return_tensors="pt")
    generated_output=model.generate(**tokenized_inputs,max_new_tokens=max_new_tokens,do_sample=False)
    text=tokenizer.decode(generated_output[0],skip_special_tokens=True)
    return text

# Step 5 - greedy_decode
import torch


def greedy_decode(logits):
    """Return the argmax token id from a single-row logits vector."""
    # TODO: return the token id with the largest logit as a Python int
    temp=logits.argmax()
    return int(temp)

# Step 6 - sample_with_temperature
def sample_with_temperature(logits, temperature):
    # TODO: rescale logits by temperature, softmax, and sample one token id
    scaled_logits = logits/ temperature
    ans=torch.softmax(scaled_logits, dim=-1)
    res=torch.multinomial(ans,1)
    return res.item()

# Step 7 - top_k_filter
def top_k_filter(logits, k):
    """Keep the k largest logits and set the rest to -inf."""

    actual_k = min(k, logits.shape[-1])

    topk = torch.topk(logits, k=actual_k, dim=-1)

    result = torch.full_like(logits, float("-inf"))

    result.scatter_(
        dim=-1,
        index=topk.indices,
        src=topk.values
    )

    return result

# Step 8 - top_p_filter
def top_p_filter(logits, p):
    # TODO: mask logits outside the smallest cumulative-probability nucleus of size p.
    logits = torch.tensor(logits, dtype=torch.float32)
    normal=torch.softmax(logits, dim=-1)
    sorted_probs, sorted_indices= torch.sort(normal, descending=True)
    cum_values=torch.cumsum(sorted_probs,dim=-1)
    res=cum_values-sorted_probs
    keep=res<p
    kept_indices = sorted_indices[keep]
    result = torch.full_like(logits, float("-inf"))
    result[kept_indices] = logits[kept_indices]
    return result

# Step 9 - build_synthetic_instruction_dataset
def build_synthetic_instruction_dataset():
    # TODO: return a small in-memory list of {'prompt', 'response'} dicts for SFT
    temp=[]
    dict1={}
    dict1["prompt"]="what is 2+2"
    dict1["response"]="4"
    temp.append(dict1)
    dict2={}
    dict2["prompt"]="what is 4+2"
    dict2["response"]="6"
    temp.append(dict2)
    dict3={}
    dict3["prompt"]="what is 4+4"
    dict3["response"]="8"
    temp.append(dict3)
    dict4={}
    dict4["prompt"]="what is 4+3"
    dict4["response"]="7"
    temp.append(dict4)
    return temp

# Step 10 - format_example
def format_example(example):
    # TODO: render {'prompt','response'} into one training string with role markers
    temp="### Instruction:\n"+example["prompt"]+"\n\n### Response:\n"+example["response"]
    return temp

# Step 11 - apply_template
def apply_template(examples):
    # TODO: apply format_example to each item in examples and return the list of strings.
    res=[]
    for i in examples:
        temp="### Instruction:\n"+i["prompt"]+"\n\n### Response:\n"+i["response"]
        res.append(temp)
    return res

# Step 12 - tokenize_example
def tokenize_example(tokenizer, text, max_length=64):
    # TODO: encode `text` with truncation at max_length, no padding, return list[int]
    tokenized_inputs=tokenizer(text,truncation=True,max_length=max_length, padding = False)
    res=[]
    return tokenized_inputs["input_ids"]

# Step 13 - build_labels
def build_labels(input_ids):
    # TODO: return a fresh list equal to input_ids to serve as next-token labels
    labels=list(input_ids)
    return labels

# Step 14 - mask_prompt_labels
def mask_prompt_labels(labels, prompt_length):
    # TODO: replace the first prompt_length entries of labels with -100 and return the new list
    n=len(labels)
    labels_copy=list(labels)
    t=prompt_length
    if n<prompt_length:
        t=n 
    for i in range(0,t):
        labels_copy[i]=-100
    return labels_copy

# Step 15 - pad_batch
def pad_batch(sequences, pad_id):
    # TODO: right-pad a list of token id sequences to the longest length using pad_id
    sequences_dup=[]
    for i in sequences:
        sequences_dup.append(list(i))
    longest_length=0
    for i in sequences_dup:
        if len(i)>longest_length:
            longest_length=len(i)
    for i in sequences_dup:
        if len(i)!=longest_length:
            for j in range(0,longest_length-len(i)):
                i.append(pad_id)
    return sequences_dup

# Step 16 - make_attention_mask
def make_attention_mask(padded_ids, pad_id):
    # TODO: return a same-shape 0/1 mask with 1 where token != pad_id else 0
    padid_dup=[]
    for i in padded_ids:
        padid_dup.append(list(i))
    for i in padid_dup:
        for j in range(0,len(i)):
            if i[j]!=pad_id:
                i[j]=1
            else:
                i[j]=0
    return padid_dup

