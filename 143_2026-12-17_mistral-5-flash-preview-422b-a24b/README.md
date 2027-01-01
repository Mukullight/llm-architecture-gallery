# Mistral 5 Flash Preview (422B-A24B)

**Mistral AI** · Released 2026-12-17 · #143 of 152 (oldest → newest)

> Mistral 5 Flash is a vision-language model. Its text decoder combines 40 Gated DeltaProduct layers with 12 sparse multi-query attention layers.

[![Mistral 5 Flash Preview (422B-A24B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-flash-preview-422b-a24b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 422.1B total, 24.1B active (5.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Mistral 5 Ecosystem Open-Weight License |
| Model release date | 2026-12-17 |
| Decoder type | Hybrid MoE |
| Attention | Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 32 query heads. |
| Layer mix | 52 blocks (40 Gated DeltaProduct + 12 sparse MQA). 36 use shortcut latent MoE, 4 use a dense FFN, and 12 skip the FFN. |
| KV cache / token (bf16) | 15 KiB (includes indexer keys) · Very low |
| Key detail | The router selects 10 of 512 experts before the attention layer runs. These experts can run in parallel with attention. The shared expert uses the attention output. |
| Implementation note | The router reads all 5,632 input dimensions. The routed experts work in 1,536 dimensions. The model applies RMSNorm to their weighted sum before projecting it back to 5,632 dimensions. ([Mistral 5 MoE implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 30T tokens Mistral and NVIDIA pretrained Flash from scratch in two stages (21T and 9T tokens) using sequences of 8,192 tokens. Mistral supplied 91.31% of the data and NVIDIA supplied 8.69%. ([Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| Post-training methods | Not disclosed Mistral post-trained Flash using the same alignment and safety approach as in earlier releases. The model card does not specify the methods. ([Mistral 5 release](https://mistral.ai/news/mistral-5/), [Mistral 5 Flash model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#model-provenance)) |
| AA Intelligence Index v5.1 | Total score 36.7 Knowledge Work 60.6 Coding 32.7 Science 14.5 General 38.8 |
| AA Intelligence Index v5.0.2 | Total score 40.4 Knowledge Work 54.9 Coding 32.7 Science 35.1 General 38.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#mistral-5-flash)
- [Model configuration](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md)
- [Estimate memory for Mistral 5 Flash Preview 422B-A24B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-5-flash-preview-422b-a24b)

---
Source: [Mistral 5 Flash Preview (422B-A24B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-flash-preview-422b-a24b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
