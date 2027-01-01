# LFM3 (1.7B)

**Liquid AI** · Released 2026-10-27 · #121 of 152 (oldest → newest)

> Liquid AI's 1.73B dense hybrid combines short convolutions with sliding-window and global GQA in a 24-layer stack.

[![LFM3 (1.7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm3-1-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm3-1-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.73B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 128,000 |
| License | LFM Open License v1.0 |
| Model release date | 2026-10-27 |
| Decoder type | Dense hybrid |
| Attention | ShortConv plus gated GQA with QK-Norm and sliding-window/global attention |
| Layer mix | 13 ShortConv + 5 sliding-window + 6 global GQA |
| KV cache / token (bf16) | 22 KiB · Very low |
| Key detail | Uses kernel-7 ShortConv, a 256-token attention window, per-head sigmoid gates, and sandwich RMSNorm. Global attention uses 50% partial RoPE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 22T tokens Includes the last 3.5T tokens of midtraining and context extension; the separate SFT budget is excluded. ([Model card](https://huggingface.co/LiquidAI/LFM3-1.7B)) |
| Post-training methods | SFT, RL, Distillation SFT is followed by mixed-domain RL, on-policy distillation from six specialist RL teachers, and a final agentic RL stage. ([Model card](https://huggingface.co/LiquidAI/LFM3-1.7B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.0 Science N/A General 22.5 |
| AA Intelligence Index v5.0.2 | Total score 6.0 Knowledge Work 1.5 Coding 0.0 Science 0.0 General 22.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/LiquidAI/lfm3)
- [Model license](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- [Estimate memory for LFM3 1.7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm3-1-7b)

---
Source: [LFM3 (1.7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm3-1-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
