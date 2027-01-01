# Laguna XS.2 (33B)

**Poolside** · Released 2026-04-28 · #70 of 152 (oldest → newest)

> Poolside's open-weight agentic coding MoE uses mixed sliding-window/global attention and activates only 3B of 33B parameters per token.

[![Laguna XS.2 (33B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-xs2.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-xs2.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 33B total, 3B active (9.1% active) |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-04-28 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 30 sliding-window + 10 global |
| KV cache / token (bf16) | 160 KiB · Moderate |
| Key detail | Uses per-layer query-head counts, a 512-token SWA window, sigmoid MoE routing, and one shared expert alongside the top-8 routed experts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >30T tokens Pretraining tokens seen, sampled from a pool of about 27T unique tokens. The corpus size and training budget are different quantities. ([Technical report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf)) |
| Post-training methods | SFT, RLVR Supervised instruction tuning is followed by reinforcement learning with verifiable rewards using CISPO. ([Technical report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Attention Budgeting](https://sebastianraschka.com/llm-architecture-gallery/attention-budgeting/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A73-layer-wise-attention-budgeting-laguna-xs2)
- [Model configuration](https://huggingface.co/poolside/Laguna-XS.2/blob/main/config.json)
- [Technical report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf)
- [Model license](https://huggingface.co/poolside/Laguna-XS.2/blob/main/LICENSE.md)
- [Estimate memory for Laguna XS.2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=laguna-xs-2)

---
Source: [Laguna XS.2 (33B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-xs-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
