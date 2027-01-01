# Xiaomi MiMo-V2.5-Pro (1.02T)

**Xiaomi** · Released 2026-04-22 · #65 of 152 (oldest → newest)

> Trillion-parameter sparse MoE model for long-horizon agentic and software-engineering tasks.

[![Xiaomi MiMo-V2.5-Pro (1.02T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo25-pro.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo25-pro.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.02T total, 42B active (4.1% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 152,576 (~152k) |
| License | MIT License |
| Model release date | 2026-04-22 |
| Decoder type | Sparse MoE |
| Attention | GQA with 6:1 sliding-window/global attention |
| Layer mix | 60 sliding-window + 10 global |
| KV cache / token (bf16) | 350 KiB · Very high |
| Key detail | Scales the MiMo-V2.5 Pro stack to 70 layers, 384 routed experts, top-8 routing, and a 1M-token context window. Three MTP modules with dense feed-forward networks draft tokens for the main decoder. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.612 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 27T tokens Reported pretraining budget for the Pro model. ([Model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro)) |
| Post-training methods | SFT, RL, Distillation SFT, domain-specialized RL teachers, and multi-teacher on-policy distillation (MOPD). ([Model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 15.1 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 26.0 General 34.6 Scientific 19.8 Coding 25.3 Agents 22.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/blob/main/config.json)
- [Technical report](https://mimo.xiaomi.com/mimo-v2-5)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2.5-Pro 1.02T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-5-pro-1-02t)

---
Source: [Xiaomi MiMo-V2.5-Pro (1.02T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-5-pro-1-02t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
