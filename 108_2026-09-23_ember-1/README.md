# Ember-1 (2.8T)

**Fireworks AI** · Released 2026-09-23 · #108 of 152 (oldest → newest)

> Fireworks' Kimi K3 derivative, post-trained for shorter reasoning traces. Architecture details follow the published Kimi K3 base model; the diagram focuses on its text backbone.

[![Ember-1 (2.8T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ember-1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ember-1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.8T total, 104B active (3.7% active) |
| Context (tokens) | 1,048,576 |
| License | N/A |
| Model release date | 2026-09-23 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Kimi Delta Attention and Gated MLA with NoPE |
| Layer mix | 69 KDA + 24 Gated MLA |
| KV cache / token (bf16) | 27 KiB · Low |
| Key detail | Inherits Kimi K3's eight Block Attention Residual groups and Stable LatentMoE, with one dense layer followed by 92 MoE layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Derived from Kimi K3; the release does not disclose a pretraining-token total. ([Ember-1 release](https://fireworks.ai/blog/ember-1)) |
| Post-training methods | Not disclosed The release describes additional training to shorten reasoning but does not name its training stages. ([Ember-1 release](https://fireworks.ai/blog/ember-1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Architecture source](https://fireworks.ai/blog/ember-1)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)
- [Technical report](https://fireworks.ai/blog/ember-1)
- [Estimate memory for Ember-1](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ember-1)

---
Source: [Ember-1 (2.8T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ember-1/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
