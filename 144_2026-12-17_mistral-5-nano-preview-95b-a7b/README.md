# Mistral 5 Nano Preview (95B-A7B)

**Mistral AI** · Released 2026-12-17 · #144 of 152 (oldest → newest)

> Mistral 5 Nano is a vision-language model. Its text decoder combines 32 Gated DeltaProduct layers with 8 sparse multi-query attention layers.

[![Mistral 5 Nano Preview (95B-A7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-nano-preview-95b-a7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-5-nano-preview-95b-a7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 95.2B total, 6.7B active (7.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Mistral 5 Ecosystem Open-Weight License |
| Model release date | 2026-12-17 |
| Decoder type | Hybrid MoE |
| Attention | Gated DeltaProduct and sparse multi-query attention (MQA). A DeepSeek Sparse Attention indexer selects up to 2,048 positions per token for all 16 query heads. |
| Layer mix | 40 blocks (32 Gated DeltaProduct + 8 sparse MQA). 28 use shortcut latent MoE, 4 use a dense FFN, and 8 skip the FFN. |
| KV cache / token (bf16) | 10 KiB (includes indexer keys) · Very low |
| Key detail | The router selects 10 of 512 experts before the attention layer runs. These experts can run in parallel with attention. The shared expert uses the attention output. |
| Implementation note | The router reads all 3,072 input dimensions. The routed experts work in 768 dimensions. The model applies RMSNorm to their weighted sum before projecting it back to 3,072 dimensions. ([Mistral 5 MoE implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 21T tokens Mistral and NVIDIA pretrained Nano from scratch in two stages (14.7T and 6.3T tokens) using sequences of 8,192 tokens. ([Mistral 5 Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#model-provenance)) |
| Post-training methods | Not disclosed Mistral post-trained Nano using the same alignment and safety approach as in earlier releases. The model card does not specify the methods. ([Mistral 5 release](https://mistral.ai/news/mistral-5/), [Mistral 5 Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#model-provenance)) |
| AA Intelligence Index v5.1 | Total score 33.3 Knowledge Work 56.9 Coding 30.0 Science 12.0 General 34.2 |
| AA Intelligence Index v5.0.2 | Total score 35.6 Knowledge Work 51.5 Coding 30.0 Science 26.9 General 34.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#mistral-5-nano)
- [Model configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
- [Estimate memory for Mistral 5 Nano Preview 95B-A7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-5-nano-preview-95b-a7b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html#measured-ram-and-speed)

---
Source: [Mistral 5 Nano Preview (95B-A7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-nano-preview-95b-a7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
