# nanoGPT with RoPE and DPO

A from-scratch GPT implementation extended with Rotary Positional Embeddings (RoPE) 
and Direct Preference Optimization (DPO).

## What's implemented

- **Transformer architecture**: multi-head self-attention, feedforward blocks, 
  layer norm, weight tying between embedding and output layers
- **Rotary Positional Embeddings (RoPE)**: implemented from scratch, applied to 
  queries and keys before attention
- **Flash attention**: via `torch.nn.functional.scaled_dot_product_attention` 
  with causal masking
- **Mixed precision training**: `torch.autocast` + gradient scaling for faster 
  training on GPU
- **Gradient clipping** and a cosine learning rate schedule with warmup
- **Direct Preference Optimization (DPO)**: implemented from scratch following 
  the Bradley-Terry preference model, using a frozen reference model for 
  KL regularization
- **Checkpointing**: model and optimizer state persisted to Google Drive, so 
  training doesn't need to restart from scratch across sessions

## Data

Trained on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), 
streamed and tokenized with GPT-2's BPE tokenizer (via `tiktoken`).

## Experiments

### RoPE vs. Learned Positional Embeddings

Ran an ablation comparing RoPE against standard learned positional embeddings, 
same architecture and training budget otherwise.

![RoPE vs Learned PE ablation](rope_ablation.png)

[ADD 1-2 SENTENCES HERE once you see the result]

### DPO Fine-tuning

Fine-tuned the RoPE-pretrained model using DPO on preference pairs generated 
by sampling multiple completions per prompt and ranking them by log-probability 
under the reference model. [ADD A NOTE ONCE DONE]

## Model

~20M parameters, 8 layers, 8 heads, 256 embedding dimension, 64-token block size.

## Notes

This is a small-scale project built to understand the mechanics of modern LLM 
training (RoPE, flash attention, preference optimization) rather than to match 
production-scale model quality — training compute is a single Colab GPU.
