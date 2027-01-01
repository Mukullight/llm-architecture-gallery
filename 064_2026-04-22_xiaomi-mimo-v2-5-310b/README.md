# Xiaomi MiMo-V2.5 (310B)

**Xiaomi** · Released 2026-04-22 · #64 of 152 (oldest → newest)

> Omnimodal sparse MoE model that extends the MiMo-V2-Flash backbone with vision and audio encoders.

[![Xiaomi MiMo-V2.5 (310B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo-v2-5-310b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xiaomi-mimo-v2-5-310b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 310B total, 15B active (4.8% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2026-04-22 |
| Decoder type | Sparse omnimodal MoE |
| Attention | GQA with 8 sliding-window and 4 global KV heads. Keys have 192 dimensions and values have 128. |
| Layer mix | 39 sliding-window + 9 global |
| KV cache / token (bf16) | 217.5 KiB · High |
| Key detail | Adds native image, video, and audio encoders to the MiMo-V2-Flash-style sparse MoE backbone with MTP support. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.707 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~48T tokens Reported total for text and multimodal pretraining. ([Model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.5)) |
| Post-training methods | SFT, RL, Distillation SFT, agentic RL, and multi-teacher on-policy distillation (MOPD). ([Model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.5)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 12.3 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 21.8 General 30.4 Scientific 15.5 Coding 21.9 Agents 17.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.5/blob/main/config.json)
- [Technical report](https://mimo.xiaomi.com/mimo-v2-5)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2.5/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2.5 310B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-5-310b)

---
Source: [Xiaomi MiMo-V2.5 (310B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-5-310b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
