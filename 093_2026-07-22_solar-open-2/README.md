# Solar Open 2 (250B)

**Upstage** · Released 2026-07-22 · #93 of 152 (oldest → newest)

> Upstage's sparse hybrid alternates one gated GQA layer with three Kimi Delta Attention layers and reaches a 1M-token context without positional embeddings.

[![Solar Open 2 (250B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/solar-open-2.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/solar-open-2.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 250B total, 15B active (6% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 196,608 (~197k) |
| License | Upstage Solar License |
| Model release date | 2026-07-22 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Kimi Delta Attention and gated GQA with NoPE |
| Layer mix | 12 gated GQA + 36 Kimi Delta Attention |
| KV cache / token (bf16) | 48 KiB · Low |
| Key detail | Uses a repeating gated-GQA/KDA hybrid stack, kernel-4 ShortConv in KDA, and top-8 routing over 320 experts plus one shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~12T additional tokens After selective weight transfer from Solar Open 1, the stages consume 10T + 1T + 0.9T tokens. ([Technical report](https://arxiv.org/html/2607.20062v1)) |
| Post-training methods | SFT, RLVR, Distillation SFT and multi-domain verifiable RL are followed by specialist training and multi-teacher on-policy distillation. ([Technical report](https://arxiv.org/html/2607.20062v1)) |
| AA Intelligence Index v4.3.2 | Total score 24.7 General N/A Scientific 17.1 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/config.json)
- [Technical report](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/Solar_Open_2_Tech_Report.pdf)
- [Model license](https://huggingface.co/upstage/Solar-Open2-250B/blob/main/LICENSE)
- [Estimate memory for Solar Open 2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=solar-open-2)

---
Source: [Solar Open 2 (250B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/solar-open-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
