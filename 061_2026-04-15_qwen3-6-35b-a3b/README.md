# Qwen3.6 (35B-A3B)

**Alibaba Cloud** · Released 2026-04-15 · #61 of 152 (oldest → newest)

> Compact Qwen3.6 open-weight MoE that keeps the Qwen3.5 hybrid Gated DeltaNet/Gated Attention recipe while activating only about 3B parameters.

[![Qwen3.6 (35B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-6-35b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-6-35b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 35B total, 3B active (8.6% active) |
| Context (tokens) | 262,144 native (1,010,000 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2026-04-15 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 10 gated attention + 30 DeltaNet |
| KV cache / token (bf16) | 20 KiB · Very low |
| Key detail | Uses 256 experts with 8 routed plus 1 shared expert active inside a 40-layer hybrid stack. A separate MTP layer can draft tokens for the decoder to verify. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report the pretraining token count. ([Model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)) |
| Post-training methods | Not disclosed The card identifies a post-trained checkpoint without naming the methods. ([Model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 8.9 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 18.2 General 28.7 Scientific 11.3 Coding 18.3 Agents 12.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json)
- [Technical report](https://qwen.ai/blog?id=qwen3.6-35b-a3b)
- [Model license](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/LICENSE)
- [Estimate memory for Qwen3.6 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-6-35b-a3b)

---
Source: [Qwen3.6 (35B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-6-35b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
