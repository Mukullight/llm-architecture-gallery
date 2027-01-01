# Qwen3 Next (80B-A3B)

**Alibaba Cloud** · Released 2025-09-09 · #28 of 152 (oldest → newest)

> Efficiency-focused Qwen refresh that swaps standard attention for a DeltaNet-attention hybrid.

[![Qwen3 Next (80B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-next-80b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-next-80b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 80B total, 3B active (3.8% active) |
| Context (tokens) | 262,144 native (1,010,000 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-09-09 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 12 gated attention + 36 DeltaNet |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Adds many more experts, a shared expert, native 262k context, and MTP for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 15T tokens Base pretraining count reported for Qwen3-Next-80B-A3B. ([Model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)) |
| Post-training methods | RL The release describes RL for the Instruct and Thinking variants without detailing the full recipe. ([Release blog](https://qwen.ai/blog?id=qwen3-next)) |
| AA Intelligence Index v4.3.2 | Total score 9.6 General N/A Scientific 3.8 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A7121-expert-size-and-number)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/LICENSE)
- [Estimate memory for Qwen3 Next 80B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-next-80b-a3b)

---
Source: [Qwen3 Next (80B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-next-80b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
