# Xiaomi MiMo-V2.6-Pro-RL (1.02T)

**Xiaomi** · Released 2026-09-21 · #107 of 152 (oldest → newest)

> Omnimodal sparse MoE model with the MiMo-V2.5-Pro text backbone and mixed-domain reinforcement learning. The release includes three native MTP layers and a separate five-layer DFlash drafter.

[![Xiaomi MiMo-V2.6-Pro-RL (1.02T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-pro.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-pro.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.02T total, 42B active (4.1% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 152,576 (~152k) |
| License | MIT License |
| Model release date | 2026-09-21 |
| Decoder type | Sparse omnimodal MoE |
| Attention | GQA with 6:1 sliding-window/global attention |
| Layer mix | 60 sliding-window + 10 global |
| KV cache / token (bf16) | 350 KiB · Very high |
| Key detail | Uses 384 routed experts with top-8 routing, one dense prefix layer, no shared experts, and a 128-token sliding window. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.612 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 30T tokens 27T text-stage tokens plus 3T omni-stage tokens. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| Post-training methods | SFT, RLVR, Distillation Short SFT, mixed-task GRPO using tests and agentic graders, and MOPD2 distillation described in the series recipe. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| AA Intelligence Index v5.1 | Total score 27.4 Knowledge Work 48.6 Coding 28.5 Science 4.2 General 28.0 |
| AA Intelligence Index v5.0.2 | Total score 29.9 Knowledge Work 45.9 Coding 28.5 Science 17.0 General 28.0 |
| AA Intelligence Index v4.3.2 | Total score 46.3 General 42.3 Scientific 38.0 Coding 47.9 Agents 54.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/config.json)
- [Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2.6-Pro-RL 1.02T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-6-pro-rl-1-02t)

---
Source: [Xiaomi MiMo-V2.6-Pro-RL (1.02T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-6-pro-rl-1-02t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
