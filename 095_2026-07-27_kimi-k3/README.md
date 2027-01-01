# Kimi K3 (2.8T)

**Moonshot AI** · Released 2026-07-27 · #95 of 152 (oldest → newest)

> 2.8T sparse hybrid that combines a 3:1 KDA and Gated MLA stack with Block Attention Residuals and Stable LatentMoE. It is also native multimodal, but the figure focuses on the text portion.

[![Kimi K3 (2.8T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k3.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.8T total, 104B active (3.7% active) |
| Context (tokens) | 1,048,576 |
| License | Kimi K3 License |
| Model release date | 2026-07-27 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Kimi Delta Attention and Gated MLA with NoPE |
| Layer mix | 69 KDA + 24 Gated MLA |
| KV cache / token (bf16) | 27 KiB · Low |
| Key detail | Uses eight Block Attention Residual groups and Stable LatentMoE with 16 of 896 routed experts active per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The report describes native multimodal pretraining and context extension without publishing the total training tokens. Moonshot pretrained one MTP layer and later fine-tuned it into an EAGLE-3 drafter. ([Technical report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)) |
| Post-training methods | SFT, RL, Distillation SFT is followed by domain- and effort-specialized RL, then multi-teacher on-policy distillation into one model. ([Technical report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 45.9 Coding N/A Science 21.1 General N/A |
| AA Intelligence Index v4.3.2 | Total score 43.6 General 45.8 Scientific 35.2 Coding 36.1 Agents 51.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Architecture source](https://www.kimi.com/blog/kimi-k3)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)
- [Technical report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)
- [Model license](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE)
- [Estimate memory for Kimi K3](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k3)

---
Source: [Kimi K3 (2.8T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k3/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
