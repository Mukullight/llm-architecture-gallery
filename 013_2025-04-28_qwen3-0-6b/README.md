# Qwen3 (0.6B)

**Alibaba Cloud** · Released 2025-04-28 · #13 of 152 (oldest → newest)

> Tiny current-generation Qwen model that trades width for more depth and a low memory footprint.

[![Qwen3 (0.6B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-0-6b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-0-6b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 0.6B parameters |
| Context (tokens) | 32,768 |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Dense |
| Attention | GQA |
| Layer mix | 28 GQA |
| KV cache / token (bf16) | 112 KiB · Moderate |
| Key detail | Deeper than Llama 3.2 1B and unusually practical for local experiments and teaching. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈36T tokens Family pretraining budget; excludes post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, Distillation Instruction/reasoning counterpart uses response-supervised and on-policy teacher distillation. Base checkpoints have no post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A761-qwen3-dense)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/LICENSE)
- [Estimate memory for Qwen3 0.6B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-0-6b)

---
Source: [Qwen3 (0.6B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-0-6b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
