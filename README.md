# Transformer LM from Scratch

Two small, readable PyTorch notebooks that build a language model from scratch, written as a hands-on exercise in understanding how modern LLM architectures work. Both are trained on a corpus of classical Persian poetry, so the models learn to continue a line of verse.

The goal is **understanding, not state-of-the-art results**: the models are tiny, and the code is meant to be read end to end.

## Notebooks

| Notebook | What it is |
|---|---|
| [`transformer-01.ipynb`](transformer-01.ipynb) | A dense, decoder-only Transformer in the style of Llama |
| [`transformer-02.ipynb`](transformer-02.ipynb) | A toy version of newer frontier-model ideas: Mixture-of-Experts, hybrid attention, multi-token prediction |

### 01: Dense decoder-only Transformer

- Token embeddings, followed by a stack of pre-norm Transformer blocks
- Causal self-attention with **rotary positional embeddings (RoPE)**, using PyTorch's fused `scaled_dot_product_attention`
- **SwiGLU** feed-forward network
- **RMSNorm** instead of LayerNorm
- Weight-tied input/output embeddings

Default config: 4 layers, `d_model=256`, 8 heads, context length 256.

### 02: MoE + hybrid attention + multi-token prediction

Builds on the dense model with techniques seen in recent large models (Qwen, DeepSeek, Kimi-style), at toy scale:

- **Mixture-of-Experts** feed-forward: 8 SwiGLU experts per layer, a learned router that activates the top 2 per token, and a load-balancing auxiliary loss
- **Hybrid attention**: most layers use gated linear attention (linear in sequence length), and every 4th layer keeps full rotary self-attention
- **Multi-token prediction (MTP)**: an extra head predicts one more token ahead, adding a denser training signal

Everything else (RMSNorm, SwiGLU, weight tying, optimizer, schedule) matches notebook 01.

Default config: 4 layers, `d_model=32`, 8 experts, context length 256 in the model and 32 for training windows.

## Training setup (shared by both)

- **Tokenizer**: SentencePiece BPE, trained automatically on `data.txt` if `tokenizer.model` doesn't exist
- **Data**: the corpus is tokenized once and chunked into fixed-length windows for next-token prediction
- **Optimization**: AdamW, linear warmup then cosine learning-rate decay, gradient clipping, optional mixed precision (auto-enabled on CUDA)
- **Checkpointing**: saved every epoch to `checkpoint/`, along with `model_config.json`
- **Generation**: temperature + top-k sampling from a saved checkpoint

## Getting started

```bash
pip install torch numpy sentencepiece jupyter
```

1. Put your training text in `data.txt` (one poem line per line, UTF-8)
2. Open a notebook and run the cells top to bottom
3. The last cells load the checkpoint and generate text from a prompt:

```python
prompt = "جانا چو دلم دارد درد از سر زلف تو"
output = generate(model, tokenizer, prompt,
                  max_seq_len=model_cfg.max_seq_len,
                  max_new_tokens=100, temperature=0.8, top_k=40, device=device)
```

Both notebooks write to the same `checkpoint/` and `tokenizer.model` paths by default. If you run both, change `checkpoint_dir` and the tokenizer prefix in one of them so they don't overwrite each other.

## Project status

Work in progress. This is a learning project and more experiments may be added.

## Notes

- These models are intentionally small. Expect rough, poetry-flavoured output rather than fluent text.
- Notebook 02 is a structural miniature of the ideas, so don't read its results as evidence of how those techniques perform at scale.
