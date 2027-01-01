# Xiaomi MiMo-V2-Flash (309B)

**Xiaomi** · Released 2025-12-16 · #38 of 152 (oldest → newest)

> Large MoE model that pushes sliding-window attention harder than most contemporaries.

[![Xiaomi MiMo-V2-Flash (309B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo-v2-flash-309b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo-v2-flash-309b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 309B total, 15B active (4.9% active) |
| Context (tokens) | 262,144 |
| License | MIT License |
| Model release date | 2025-12-16 |
| Decoder type | Sparse MoE |
| Attention | GQA with 8 sliding-window and 4 global KV heads. Keys have 192 dimensions and values have 128. |
| Layer mix | 39 sliding-window + 9 global |
| KV cache / token (bf16) | 217.5 KiB · High |
| Key detail | Uses an unusually small 128-token local window plus multi-token prediction. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.707 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 27T tokens Reported pretraining budget. ([Model card](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash)) |
| Post-training methods | SFT, RL, Distillation, RLVR SFT, domain-specialized RL, and multi-teacher on-policy distillation. Verifiable tasks use programmatic and LLM verification; subjective helpfulness and safety use rubric-based LLM rewards. ([Technical report](https://arxiv.org/html/2601.02780v1)) |
| AA Intelligence Index v4.3.2 | Total score 16.0 General N/A Scientific 4.3 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A719-xiaomi-mimo-v2-flash)
- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2601.02780)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2-Flash 309B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-flash-309b)

---
Source: [Xiaomi MiMo-V2-Flash (309B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-flash-309b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
