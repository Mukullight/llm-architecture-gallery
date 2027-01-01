# Kimi K3.1 Pro (2.8T)

**Moonshot AI** · Released 2026-11-04 · #124 of 152 (oldest → newest)

> Post-trained from Kimi K3, with its 24 Gated MLA layers converted to Gated DeepSeek Sparse Attention. The figure shows the text backbone of this native multimodal model.

[![Kimi K3.1 Pro (2.8T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3-1-pro.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3-1-pro.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.8T total, 104B active (3.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 163,840 (~160k) |
| License | Kimi K3.1 Pro License |
| Model release date | 2026-11-04 |
| Decoder type | Sparse hybrid |
| Attention | Kimi Delta Attention and Gated MLA with DeepSeek Sparse Attention and NoPE |
| Layer mix | 69 KDA + 24 Gated DSA |
| KV cache / token (bf16) | 33 KiB · Low |
| Key detail | Keeps eight Block Attention Residual groups and Stable LatentMoE with 16 of 896 routed experts plus two shared experts per token. The DSA indexer selects up to 2,048 tokens using 32 heads of 128 dimensions. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Derived from Kimi K3; the release card does not disclose a pretraining-token total for K3.1 Pro. ([Model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)) |
| Post-training methods | RL The K3.1 Pro update is post-trained from K3 using large-scale joint RL across hundreds of domains. The card does not specify the reward types. ([Model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)) |
| AA Intelligence Index v5.1 | Total score 43.1 Knowledge Work 59.6 Coding 42.5 Science 22.6 General 47.0 |
| AA Intelligence Index v5.0.2 | Total score 46.6 Knowledge Work 56.1 Coding 42.5 Science 40.4 General 47.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Architecture source](https://www.kimi.ai/blog/kimi-k3-1-pro)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)
- [Model license](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE)
- [Estimate memory for Kimi K3.1 Pro](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k3-1-pro)

---
Source: [Kimi K3.1 Pro (2.8T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3-1-pro/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
