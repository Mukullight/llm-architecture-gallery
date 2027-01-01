# Qwen3 (30B-A3B)

**Alibaba Cloud** · Released 2025-04-28 · #15 of 152 (oldest → newest)

> Small sparse Qwen3 model that sits close to GPT-OSS in active size but uses a deeper stack.

[![Qwen3 (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 32,768 native (131,072 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 48 GQA |
| KV cache / token (bf16) | 96 KiB · Moderate |
| Key detail | Deeper, narrower MoE alternative to GPT-OSS without a shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈36T tokens Family pretraining budget; excludes post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, Distillation Instruction/reasoning counterpart uses response-supervised and on-policy teacher distillation. Base checkpoints have no post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 6.6 General N/A Scientific 2.3 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A79-gpt-oss)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE)
- [Estimate memory for Qwen3 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-30b-a3b)

---
Source: [Qwen3 (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
