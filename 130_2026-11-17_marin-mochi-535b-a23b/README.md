# Marin Mochi (535B-A23B)

**Open Athena** · Released 2026-11-17 · #130 of 152 (oldest → newest)

> Marin's base model combines latent MoE with gated grouped-query attention. Every fourth layer attends to the full context. The other layers use a 2,048-token window.

[![Marin Mochi (535B-A23B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 535.48B total, 22.76B active non-embedding (4.3% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 128,256 (~128k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-11-17 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE. |
| Layer mix | 36 sliding-window + 12 global GQA |
| KV cache / token (bf16) | 252 KiB · High |
| Key detail | Each token uses 8 of 384 routed SwiGLU experts at half width (3,072 dimensions) and 2 shared experts at full width (6,144). Kernel-4 short convolutions act on the keys, the attention output, and the MoE output. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 18.2T tokens The pretraining run extended context from 4k to 16k, then 65k and 262k tokens. The final checkpoint is step 393,491. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/), [Marin Mochi model card](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B)) |
| Post-training methods | None (base model) All 57 released checkpoints are base models from the pretraining run. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://marin.community/blog/2026/11/09/marin-535b-architecture/#architecture)
- [Model configuration](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/config.json)
- [Technical report](https://marin.community/blog/2026/11/09/marin-535b-architecture/)
- [Model license](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/LICENSE)
- [Estimate memory for Marin Mochi 535B-A23B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=marin-mochi-535b-a23b)

---
Source: [Marin Mochi (535B-A23B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
