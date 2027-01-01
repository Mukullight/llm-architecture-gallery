# Qwen3 (4B)

**Alibaba Cloud** · Released 2025-04-28 · #17 of 152 (oldest → newest)

> Mid-size dense Qwen3 model used here as a clean baseline against SmolLM3 and Tiny Aya.

[![Qwen3 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 32,768 native (131,072 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 144 KiB · Moderate |
| Key detail | Compact Qwen3 dense stack with QK-Norm and a 151k vocabulary. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈36T tokens Family pretraining budget; excludes post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, Distillation Instruction/reasoning counterpart uses response-supervised and on-policy teacher distillation. Base checkpoints have no post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 6.6 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A77-smollm3)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2505.09388)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
- [Model license](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE)
- [Estimate memory for Qwen3 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-4b)

---
Source: [Qwen3 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
