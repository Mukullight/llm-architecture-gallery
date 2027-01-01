# ERNIE 5.5 Flash Base (280B)

**Baidu** · Released 2026-11-05 · #125 of 152 (oldest → newest)

> Text-only base model with 37 heavily compressed attention layers and 6 MLA/DSA layers. Pretrained with up to 128K tokens of context; fine-tuning and inference support 1M tokens.

[![ERNIE 5.5 Flash Base (280B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ernie-5-5-flash-base.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ernie-5-5-flash-base.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 280B total, 14B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 201,216 (~201k) |
| License | ERNIE 5.5 Flash Base Model License Agreement v1.0 |
| Model release date | 2026-11-05 |
| Decoder type | Sparse MoE |
| Attention | Gated HCA and MLA with DeepSeek Sparse Attention, VHA, and QK-Norm |
| Layer mix | 37 HCA + 6 MLA/DSA; 1 dense FFN + 42 latent MoE |
| KV cache / token (bf16) | 8.5390625 KiB (growing global cache only) · Very low |
| Key detail | Four-stream mHC surrounds attention and latent MoE. Two sigmoid routers select 10 of 512 routed experts, alongside one always-active shared expert. ECHO reuses the final backbone layer for multi-token prediction. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 33.5T tokens Text-only pretraining from scratch. ([ERNIE 5.5 Flash Base model card](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base)) |
| Post-training methods | None (base model) Released at the end of pretraining, before any mid-training or post-training. ([ERNIE 5.5 Flash Base model card](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://ernie.baidu.com/release/ernie-5-5-flash-base/)
- [Model configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/blob/main/config.json)
- [Model license](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/blob/main/LICENSE)
- [Estimate memory for ERNIE 5.5 Flash Base](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ernie-5-5-flash-base)

---
Source: [ERNIE 5.5 Flash Base (280B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ernie-5-5-flash-base/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
