# Qwen3.8 (27B)

**Alibaba Cloud** · Released 2026-08-14 · #99 of 152 (oldest → newest)

> Dense 27B native vision-language model with a 64-layer Gated DeltaNet and Gated Attention language backbone; the figure omits the vision encoder and MTP head.

[![Qwen3.8 (27B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8-27b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8-27b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 27B parameters |
| Context (tokens) | 262,144 native (1,000,000 with YaRN) |
| Vocabulary | 248,320 (~248k) |
| License | Apache License 2.0 |
| Model release date | 2026-08-14 |
| Decoder type | Dense hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 16 gated attention + 48 DeltaNet |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Uses a 64-layer 3:1 Gated DeltaNet/Gated Attention decoder with partial RoPE and one MTP layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report the pretraining token count. ([Model card](https://huggingface.co/Qwen/Qwen3.8-27B)) |
| Post-training methods | Not disclosed The card identifies a post-trained checkpoint without naming the methods. ([Model card](https://huggingface.co/Qwen/Qwen3.8-27B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 11.2 Science N/A General 27.3 |
| AA Intelligence Index v5.0.2 | Total score 20.1 Knowledge Work 39.7 Coding 11.2 Science 1.9 General 27.3 |
| AA Intelligence Index v4.3.2 | Total score 33.7 General 35.9 Scientific 19.7 Coding 26.1 Agents 45.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)
- [Estimate memory for Qwen3.8 27B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-8-27b)

---
Source: [Qwen3.8 (27B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-27b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
