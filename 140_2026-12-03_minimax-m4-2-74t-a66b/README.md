# MiniMax M4 (2.74T-A66B)

**MiniMax** · Released 2026-12-03 · #140 of 152 (oldest → newest)

> MiniMax M4 uses MiniMax Sparse Attention 2 in all 68 layers and activates 66B of its 2.74T parameters per token. The diagram shows the text decoder.

[![MiniMax M4 (2.74T-A66B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.74T total, 66B active (2.4% active) |
| Context (tokens) | 24K native (1M with YaRN) |
| License | Not disclosed |
| Model release date | 2026-12-03 |
| Decoder type | Sparse MoE |
| Attention | MiniMax Sparse Attention 2 (MSA2) with shared-KV MQA and a pooled index |
| Layer mix | 68 MSA2; 4 dense FFN + 64 MoE |
| KV cache / token (bf16) | 38.25 KiB · Low |
| Key detail | The MSA2 indexer pools four keys into one and selects 128 blocks of 16 tokens per query. In the 64 MoE layers, each text token uses four of 384 routed experts and one shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed MiniMax describes joint pretraining on text, code, and interleaved visual-text data with a 24K-token context. The report gives no pretraining token total. ([MiniMax M4 technical report, section 4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)) |
| Post-training methods | SFT, RL, Distillation After supervised fine-tuning, MiniMax trains 28 specialists with reinforcement learning and combines them with multi-teacher on-policy distillation. ([MiniMax M4 technical report, sections 5 and 6](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)) |
| AA Intelligence Index v5.1 | Total score 42.7 Knowledge Work 55.2 Coding 42.2 Science 27.9 General 45.5 |
| AA Intelligence Index v5.0.2 | Total score 46.7 Knowledge Work 53.5 Coding 42.2 Science 45.6 General 45.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)
- [Estimate memory for MiniMax M4 2.74T-A66B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m4-2-74t-a66b)

---
Source: [MiniMax M4 (2.74T-A66B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m4-2-74t-a66b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
