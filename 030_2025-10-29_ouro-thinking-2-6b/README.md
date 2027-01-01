# Ouro-Thinking (2.6B)

**ByteDance** · Released 2025-10-29 · #30 of 152 (oldest → newest)

> ByteDance's dense LoopLM reuses one 48-layer MHA stack across four recurrent passes and trains an exit gate over the intermediate representations.

[![Ouro-Thinking (2.6B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ouro-2-6b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ouro-2-6b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 2.6B parameters |
| Context (tokens) | 65,536 |
| Vocabulary | 49,152 (~49k) |
| License | Apache License 2.0 |
| Model release date | 2025-10-29 |
| Decoder type | Dense |
| Attention | MHA with RoPE |
| Layer mix | 48 shared MHA layers × 4 passes |
| KV cache / token (bf16) | 1.5 MiB · Very high |
| Key detail | Reuses the same 48-layer MHA stack across four passes, yielding 192 block applications, with sandwich RMSNorm and a learned exit gate. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ≈7.7T tokens The report's rounded total covers initial pretraining, continued training, context extension, and mid-training before reasoning SFT. ([Ouro technical report](https://arxiv.org/html/2510.25741v1)) |
| Post-training methods | SFT Reasoning SFT on approximately 8.3M examples produces the Thinking release. Separate exploratory RLVR runs did not outperform the final SFT checkpoint. ([Ouro technical report](https://arxiv.org/html/2510.25741v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2510.25741)
- [Model license](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/blob/main/README.md#license)
- [Estimate memory for Ouro-Thinking 2.6B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ouro-thinking-2-6b)

---
Source: [Ouro-Thinking (2.6B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ouro-thinking-2-6b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
