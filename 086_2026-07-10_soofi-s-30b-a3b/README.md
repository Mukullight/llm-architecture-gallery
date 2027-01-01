# Soofi S (30B-A3B)

**SOOFI Consortium** · Released 2026-07-10 · #86 of 152 (oldest → newest)

> German-English base model that retrains the Nemotron 3 Nano architecture on 26.68T tokens with a fully documented data mixture.

[![Soofi S (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/soofi.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/soofi.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 31.6B total, 3.2B active (10.1% active) |
| Context (tokens) | 1,048,576 |
| License | Custom license (preview) |
| Model release date | 2026-07-10 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with 6 GQA layers and no positional embeddings (NoPE) |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | Reuses the Nemotron 3 Nano architecture without modification, isolating the effect of a German-English data and training recipe. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~26.68T tokens Consumed tokens across pretraining, annealing, and context extension; the report rounds this to ~27T. ([Technical report](https://arxiv.org/html/2607.09424v1)) |
| Post-training methods | None (base model) This entry is Soofi-S-Base. Instruction and reasoning post-training are described as future work. ([Technical report](https://arxiv.org/html/2607.09424v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Soofi-Project/Soofi-S-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2607.09424)
- [Model license](https://huggingface.co/Soofi-Project/Soofi-S-Base#license-terms-of-use)
- [Estimate memory for Soofi S 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=soofi-s-30b-a3b)

---
Source: [Soofi S (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/soofi-s-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
