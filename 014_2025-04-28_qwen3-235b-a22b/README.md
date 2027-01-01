# Qwen3 (235B-A22B)

**Alibaba Cloud** · Released 2025-04-28 · #14 of 152 (oldest → newest)

> Large sparse Qwen variant that stays very close to DeepSeek V3 while removing the shared expert.

[![Qwen3 (235B-A22B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-235b-a22b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-235b-a22b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 235B total, 22B active (9.4% active) |
| Context (tokens) | 32,768 native (131,072 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-04-28 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 94 GQA |
| KV cache / token (bf16) | 188 KiB · High |
| Key detail | High-capacity MoE design optimized for serving efficiency without a shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈36T tokens Family pretraining budget; excludes post-training. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| Post-training methods | SFT, RLVR, RLHF Cold-start/fusion SFT, reasoning RL, and general RL with human-preference rewards. ([Qwen3 technical report](https://arxiv.org/html/2505.09388v1)) |
| AA Intelligence Index v4.3.2 | Total score 8.3 General N/A Scientific 2.1 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A762-qwen3-moe)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2505.09388)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
- [Model license](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/LICENSE)
- [Estimate memory for Qwen3 235B-A22B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-235b-a22b)

---
Source: [Qwen3 (235B-A22B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-235b-a22b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
