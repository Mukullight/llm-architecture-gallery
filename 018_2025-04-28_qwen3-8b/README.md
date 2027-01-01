# Qwen3 (8B)

**Alibaba Cloud** · Released 2025-04-28 · #18 of 152 (oldest → newest)

> Dense Qwen3 baseline used here to show how little OLMo 3 changed the overall decoder recipe.

[![Qwen3 (8B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters |
| Context (tokens) | 32,768 native (131,072 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 144 KiB · Moderate |
| Key detail | Reference Qwen3 dense stack with QK-Norm and 8 KV heads. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~36T tokens Reported Qwen3 pretraining budget. ([Technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, Distillation The 8B model uses off-policy response distillation followed by on-policy teacher-logit alignment. ([Technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 6.0 General N/A Scientific 1.0 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A715-olmo-3-thinking)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2505.09388)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
- [Model license](https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE)
- [Estimate memory for Qwen3 8B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-8b)

---
Source: [Qwen3 (8B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
