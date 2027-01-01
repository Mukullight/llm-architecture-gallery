# LongCat-2.5 (1.6T-A48B)

**Meituan** · Released 2026-11-02 · #123 of 152 (oldest → newest)

> Meituan's native multimodal MoE combines Shortcut MoE, n-gram embeddings, and LongCat Sparse Attention. The figure shows the language backbone, with the vision encoder and MTP module omitted.

[![LongCat-2.5 (1.6T-A48B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-2-5-1-6t-a48b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-2-5-1-6t-a48b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.6T total, ~48B active (3% active) |
| Context (tokens) | 524,288 |
| Vocabulary | 163,840 (~164k) |
| License | MIT License |
| Model release date | 2026-11-02 |
| Decoder type | Sparse MoE |
| Attention | MLA with LongCat Sparse Attention (LSA) and cross-layer index reuse |
| Layer mix | 38 blocks / 76 MLA + LSA sublayers |
| KV cache / token (bf16) | 95 KiB · Moderate |
| Key detail | Reuses top-2,048 token selections across each attention pair. Shortcut MoE selects 12 of 768 learned and 128 identity experts; n-gram lookup tables hold about 135B parameters. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The release card does not publish a pretraining-token total. ([Model card](https://huggingface.co/meituan-longcat/LongCat-2.5)) |
| Post-training methods | SFT, RL, Distillation The release describes long-sequence SFT, large-scale RL, and multi-teacher full-vocabulary KL distillation. ([Model card](https://huggingface.co/meituan-longcat/LongCat-2.5)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://longcat.ai/blog/longcat-2.5)
- [Model configuration](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/main/config.json)
- [Technical report](https://longcat.ai/blog/longcat-2.5)
- [Model license](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/main/LICENSE)
- [Estimate memory for LongCat-2.5 1.6T-A48B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=longcat-2-5-1-6t-a48b)

---
Source: [LongCat-2.5 (1.6T-A48B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/longcat-2-5-1-6t-a48b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
