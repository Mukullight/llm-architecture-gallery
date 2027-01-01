# Laguna S 2.1 (118B)

**Poolside** · Released 2026-07-21 · #90 of 152 (oldest → newest)

> Poolside's 118B sparse MoE scales the Laguna XS recipe to 48 layers and 1M context while activating about 8B parameters per token.

[![Laguna S 2.1 (118B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-s-2-1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/laguna-s-2-1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 118B total, 8B active (6.8% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 100,352 (~100k) |
| License | OpenMDW License 1.1 |
| Model release date | 2026-07-21 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 36 sliding-window + 12 global GQA |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | Uses 256 routed experts with top-10 routing plus one shared expert, a dense first layer, and per-layer query-head counts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Uses the same pretraining data as XS 2.1, but the release post does not give a token count for either run. ([Release post](https://poolside.ai/blog/introducing-laguna-s-2-1)) |
| Post-training methods | SFT, RLVR SFT with partly synthetic data is followed by RL on harder tasks, including software changes checked against executable test suites. ([Release post](https://poolside.ai/blog/introducing-laguna-s-2-1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Attention Budgeting](https://sebastianraschka.com/llm-architecture-gallery/attention-budgeting/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/poolside/Laguna-S-2.1/blob/main/config.json)
- [Technical report](https://poolside.ai/blog/introducing-laguna-s-2-1)
- [Model license](https://huggingface.co/poolside/Laguna-S-2.1/blob/main/LICENSE.md)
- [Estimate memory for Laguna S 2.1](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=laguna-s-2-1)

---
Source: [Laguna S 2.1 (118B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/laguna-s-2-1/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
