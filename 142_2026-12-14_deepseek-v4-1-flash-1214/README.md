# DeepSeek-V4.1-Flash-1214 (552B)

**DeepSeek** · Released 2026-12-14 · #142 of 152 (oldest → newest)

> The December 14 checkpoint uses a 20-layer causal encoder and a 20-layer decoder with CSA2 cache sharing and Engram memory. The figure shows the text backbone.

[![DeepSeek-V4.1-Flash-1214 (552B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 129,280 |
| License | MIT License |
| Model release date | 2026-12-14 |
| Decoder type | Sparse MoE (causal encoder-decoder) |
| Attention | MLA-style CSA2 + SWA with cross-layer KV and sparse-index reuse |
| Layer mix | 20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA |
| KV cache / token (bf16) | 3.125 KiB (growing global cache only) · Very low |
| Key detail | Decoder global KV comes from final encoder states. Single-Pass mHC mixes four residual streams around each attention and MoE sublayer. The three draft layers implement DSpark. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 45T tokens (original model) DeepSeek trained the original Flash model on text and images. The 1214 release notes do not give an additional token count. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| Post-training methods | Not disclosed DeepSeek used SFT, RL, and on-policy distillation for the original Flash model. The 1214 release notes do not specify how the post-training recipe changed. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| AA Intelligence Index v5.1 | Total score 37.7 Knowledge Work 56.9 Coding 38.3 Science 19.5 General 35.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/kimi-k3-1-pro-vs-deepseek-v4-1-flash.html#deepseek-v4-1-flash-1214)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
- [Technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE)
- [Estimate memory for DeepSeek-V4.1-Flash-1214](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-1-flash-1214)

---
Source: [DeepSeek-V4.1-Flash-1214 (552B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash-1214/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
