# Nanbeige 4.2 (3B)

**BOSS Zhipin** · Released 2026-07-21 · #92 of 152 (oldest → newest)

> Compact agentic model that runs the same 22-layer dense transformer stack twice, resulting in 44 transformer blocks (layers) without duplicating the layer weights.

[![Nanbeige 4.2 (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-2-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-2-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B total, 3B non-embedding |
| Context (tokens) | 262,144 |
| Vocabulary | 166,144 (~166k) |
| License | Apache License 2.0 |
| Model release date | 2026-07-21 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 22 shared GQA layers × 2 passes |
| KV cache / token (bf16) | 176 KiB · High |
| Key detail | Reuses the same 22-layer stack for a second pass, giving 44 block applications with 3B non-embedding parameters. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28T tokens The new looped architecture was pretrained from scratch on 28T tokens. ([Nanbeige 4.2 technical report](https://arxiv.org/html/2607.22083v1)) |
| Post-training methods | SFT, RLHF, RLVR Three-stage SFT, two-stage RLHF, reasoning RL with correctness and length rewards, and agentic RL using executable task checks and action rubrics. ([Nanbeige 4.2 technical report](https://arxiv.org/html/2607.22083v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/main/config.json)
- [Technical report](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/main/Nanbeige42_report.pdf)
- [Model license](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/main/README.md)
- [Estimate memory for Nanbeige 4.2 3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nanbeige-4-2-3b)

---
Source: [Nanbeige 4.2 (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-2-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
