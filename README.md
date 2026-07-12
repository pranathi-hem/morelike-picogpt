# morelike-picogpt
# nanoGPT with RoPE and DPO

A from-scratch implementation extending a very small version of gpt with:
- Rotary Positional Embeddings (RoPE) vs learned positional embeddings ablation
- Direct Preference Optimization (DPO) fine-tuning
- Trained on FineWeb-Edu

## What's implemented
- RoPE from scratch
- Flash attention, mixed precision training, gradient clipping
- DPO loss (Bradley-Terry model) with frozen reference model
- Checkpointing to persist weights across sessions
