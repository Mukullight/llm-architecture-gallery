# Qwen3 (32B)

**Alibaba Cloud** · Released 2025-04-28 · #16 of 152 (oldest → newest)

> Large dense Qwen3 model that serves as the clearest like-for-like comparison for OLMo 3 32B.

[![Qwen3 (32B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-32b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-32b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 32B parameters |
| Context (tokens) | 32,768 native (131,072 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm |
| Layer mix | 64 GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | Reference dense Qwen stack with QK-Norm and 8 KV heads. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈36T tokens Family pretraining budget; excludes post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, RLVR, RLHF Cold-start/fusion SFT, reasoning RL, and general RL with human-preference rewards. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 7.3 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A715-olmo-3-thinking)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2505.09388)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
- [Model license](https://huggingface.co/Qwen/Qwen3-32B/blob/main/LICENSE)
- [Estimate memory for Qwen3 32B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-32b)

---
Source: [Qwen3 (32B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-32b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
