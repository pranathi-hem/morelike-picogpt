# picoGPT

A lightweight GPT-style decoder-only Transformer implemented in PyTorch to investigate the impact of **Rotary Positional Embeddings (RoPE)** compared to **learned positional embeddings**. The project reproduces a GPT architecture and performs controlled ablation experiments while keeping the model architecture and training setup fixed.

---

## Features

- Decoder-only Transformer
- Multi-head self-attention
- Layer normalization and residual connections
- Weight tying between token embeddings and output projection
- Rotary Positional Embeddings (RoPE) implemented from scratch
- Learned positional embeddings for comparison
- FlashAttention using `torch.nn.functional.scaled_dot_product_attention`
- Mixed precision training (AMP)
- Gradient clipping
- Cosine learning rate schedule with warmup
- Checkpointing and automatic training resumption
- JSON-based experiment logging

---

## Dataset

The model is pretrained on the **FineWeb-Edu** dataset using GPT-2 Byte Pair Encoding (BPE) tokenization through `tiktoken`.

---

## Model Configuration

| Hyperparameter | Value |
|---------------|------:|
| Parameters | ~20M |
| Layers | 8 |
| Attention Heads | 8 |
| Embedding Dimension | 256 |
| Context Length | 128 tokens |

---

## RoPE vs. Learned Positional Embeddings

The primary goal of this project is to compare Rotary Positional Embeddings with standard learned positional embeddings under identical training conditions.

Unlike learned positional embeddings, **RoPE encodes relative positional information by rotating query and key vectors in attention. This allows the model to naturally generalize to sequence lengths beyond those seen during training, whereas learned positional embeddings are limited to the positions for which embeddings were learned.**

The architecture, optimizer, learning rate schedule, and training budget were kept the same so that positional encoding was the only experimental variable.

<p align="center">
  <img src="rope_ablation.png" width="650">
</p>

### Result

RoPE achieved consistently lower validation loss than learned positional embeddings on this experiment, indicating better positional representations under the chosen training configuration.

---

## Motivation

This project was built to better understand how positional encoding influences Transformer performance by implementing and comparing different approaches directly in PyTorch.

Future experiments may explore:
- Context-length extrapolation with RoPE
- Different model sizes
- Larger training datasets
- Alternative positional encoding methods

---

## Additional Experiment: Tiny Shakespeare

To examine whether dataset characteristics affect positional encoding performance, the same comparison was repeated on the Tiny Shakespeare dataset.

<p align="center">
  <img src="tinyshakespeare_ablation.png" width="650">
</p>

In this experiment, learned positional embeddings achieved lower validation loss than RoPE under the selected model size and training setup. This is an observation from this specific experiment rather than a general conclusion about positional encodings.
