# JetBrains Mellum2 Thinking (12B-A2.5B)

**JetBrains** · Released 2026-06-01 · #77 of 152 (oldest → newest)

> JetBrains' Mellum2 Thinking is a compact reasoning-tuned sparse MoE for code and agentic workflows.

[![JetBrains Mellum2 Thinking (12B-A2.5B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mellum2.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mellum2.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 12B total, 2.5B active (20.8% active) |
| Context (tokens) | 131,072 |
| Vocabulary | 98,304 (~98k) |
| License | Apache License 2.0 |
| Model release date | 2026-06-01 |
| Decoder type | Sparse MoE |
| Attention | GQA with 3:1 sliding-window/full attention |
| Layer mix | 21 sliding-window + 7 full GQA |
| KV cache / token (bf16) | 56 KiB · Low |
| Key detail | Uses 64 experts with 8 active per token, a 1024-token sliding window, and YaRN scaling on full-attention layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~10.6T + 117B context-extension tokens Approximately 10.6T tokens in the main three-phase pretraining curriculum, followed by a separate approximately 117B-token long-context stage. ([Technical report](https://arxiv.org/html/2605.31268v1)) |
| Post-training methods | SFT, RLVR The Thinking checkpoint uses SFT followed by RL with verifiable rewards, using GRPO across code, math, tool use, and other tasks. ([Technical report](https://arxiv.org/html/2605.31268v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.31268)
- [Model license](https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking/blob/main/README.md)
- [Estimate memory for JetBrains Mellum2 Thinking 12B-A2.5B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=jetbrains-mellum2-thinking-12b-a2-5b)

---
Source: [JetBrains Mellum2 Thinking (12B-A2.5B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/jetbrains-mellum2-thinking-12b-a2-5b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
