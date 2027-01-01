# Inkling 2 Small (594B)

**Thinking Machines Lab** · Released 2026-11-12 · #127 of 152 (oldest → newest)

> Multimodal sparse MoE with a 48-layer decoder, 8-of-384 expert routing, and block attention residuals.

[![Inkling 2 Small (594B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-small.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-small.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 594B total, 17B active (2.9% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (~200k; padded to 201,024) |
| License | Apache License 2.0 |
| Model release date | 2026-11-12 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with Q/K L2 clipping and learned relative-position bias in a 5:1 sliding-window/global pattern |
| Layer mix | 40 sliding-window + 8 global GQA |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | Groups the decoder into eight 6-layer AttnRes blocks and adds kernel-4 short convolutions. The figure omits the vision encoder and 5-layer DSpark draft. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 8.4T + 3.8T tokens (H1 + H2) H1 covers natural language, code, and images; H2 uses newer, higher-quality data at 512K context. H3 uses about 320B tokens of reasoning and agent trajectories alongside pretraining replay, and H4 uses about 34B agent-trajectory tokens. ([Training overview](https://thinkingmachines.ai/news/inkling-2-small/)) |
| Post-training methods | RL Joint asynchronous RL with StableReinforce across 1,075 steps, over 17M rollouts, and over 3T tokens. Task-specific graders include unit tests, reference answers, LLM judges, and pairwise reward models. ([Training overview](https://thinkingmachines.ai/news/inkling-2-small/)) |
| AA Intelligence Index v5.1 | Total score 27.8 Knowledge Work 46.3 Coding 20.7 Science 4.4 General 39.7 |
| AA Intelligence Index v5.0.2 | Total score 30.7 Knowledge Work 45.0 Coding 20.7 Science 17.4 General 39.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/news/inkling-2-small/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling 2 Small](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling-2-small)

---
Source: [Inkling 2 Small (594B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-small/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
