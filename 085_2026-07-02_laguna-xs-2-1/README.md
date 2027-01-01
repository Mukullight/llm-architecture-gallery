# Laguna XS 2.1 (33B)

**Poolside** · Released 2026-07-02 · #85 of 152 (oldest → newest)

> Poolside's 33B Laguna refresh extends the sparse MoE architecture to 262k context while keeping about 3B parameters active per token.

[![Laguna XS 2.1 (33B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-xs-2-1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-xs-2-1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 33B total, 3B active (9.1% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 100,352 (~100k) |
| License | OpenMDW License 1.1 |
| Model release date | 2026-07-02 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 30 sliding-window + 10 global GQA |
| KV cache / token (bf16) | 160 KiB · Moderate |
| Key detail | Uses 256 routed experts with top-8 routing plus one shared expert, a dense first layer, and per-layer query-head counts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The version-specific release sources do not give a token total; the linked earlier report covers XS.2. ([Model card](https://huggingface.co/poolside/Laguna-XS-2.1), [Release post](https://poolside.ai/blog/introducing-laguna-xs-2-1)) |
| Post-training methods | RL The model card confirms reinforcement learning but does not publish the complete version-specific post-training recipe. ([Model card](https://huggingface.co/poolside/Laguna-XS-2.1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Attention Budgeting](https://sebastianraschka.com/llm-architecture-gallery/attention-budgeting/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/poolside/Laguna-XS-2.1/blob/main/config.json)
- [Technical report](https://huggingface.co/poolside/Laguna-XS-2.1)
- [Model license](https://huggingface.co/poolside/Laguna-XS-2.1/blob/main/LICENSE.md)
- [Estimate memory for Laguna XS 2.1](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=laguna-xs-2-1)

---
Source: [Laguna XS 2.1 (33B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-xs-2-1/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
