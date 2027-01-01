# Xiaomi MiMo-V2.6-Flash-RL (309B)

**Xiaomi** · Released 2026-09-21 · #106 of 152 (oldest → newest)

> Omnimodal sparse MoE model with the MiMo-V2.5 text backbone and mixed-domain reinforcement learning. The release includes three native MTP layers and a separate five-layer DFlash drafter.

[![Xiaomi MiMo-V2.6-Flash-RL (309B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 309B total, 15B active (4.9% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 152,576 (~152k) |
| License | MIT License |
| Model release date | 2026-09-21 |
| Decoder type | Sparse omnimodal MoE |
| Attention | GQA with sliding-window/global attention |
| Layer mix | 39 sliding-window + 9 global |
| KV cache / token (bf16) | 217.5 KiB · High |
| Key detail | Uses 256 routed experts with top-8 routing, one dense prefix layer, no shared experts, and a 128-token sliding window. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.707 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 48T tokens 26T text-stage tokens plus 22T omni-stage tokens. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| Post-training methods | SFT, RLVR, Distillation Short SFT, mixed-task GRPO using tests and agentic graders, and MOPD2 distillation described in the series recipe. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 22.5 Science N/A General 25.9 |
| AA Intelligence Index v5.0.2 | Total score 26.8 Knowledge Work 44.3 Coding 22.5 Science 14.4 General 25.9 |
| AA Intelligence Index v4.3.2 | Total score 37.9 General 32.0 Scientific 23.5 Coding 37.0 Agents 53.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json)
- [Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2.6-Flash-RL 309B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-6-flash-rl-309b)

---
Source: [Xiaomi MiMo-V2.6-Flash-RL (309B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-6-flash-rl-309b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
