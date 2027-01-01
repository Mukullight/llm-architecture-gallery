# Qwen3.6 (27B)

**Alibaba Cloud** · Released 2026-04-22 · #63 of 152 (oldest → newest)

> Dense Qwen3.6 model that keeps the Qwen3.5-style Gated DeltaNet/Gated Attention hybrid stack while replacing MoE blocks with dense FFNs.

[![Qwen3.6 (27B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-6-27b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-6-27b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 27B parameters |
| Context (tokens) | 262,144 native (1,010,000 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2026-04-22 |
| Decoder type | Dense hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 16 gated attention + 48 DeltaNet |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Uses a 64-layer dense hybrid layout with 48 DeltaNet layers and 16 full-attention layers. Qwen also released one MTP layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report the pretraining token count. ([Model card](https://huggingface.co/Qwen/Qwen3.6-27B)) |
| Post-training methods | Not disclosed The card identifies a post-trained checkpoint without naming the methods. ([Model card](https://huggingface.co/Qwen/Qwen3.6-27B)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 14.0 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 21.4 General 31.5 Scientific 12.1 Coding 21.4 Agents 17.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/config.json)
- [Technical report](https://qwen.ai/blog?id=qwen3.6-27b)
- [Model license](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/LICENSE)
- [Estimate memory for Qwen3.6 27B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-6-27b)

---
Source: [Qwen3.6 (27B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-6-27b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
