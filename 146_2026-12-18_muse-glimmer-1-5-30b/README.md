# Muse Glimmer 1.5 (30B)

**Meta** · Released 2026-12-18 · #146 of 152 (oldest → newest)

> Meta kept the 52-layer text decoder architecture from Muse Glimmer 1.0 and increased the context window from 131,072 to 1,048,576 tokens. The new vision encoder also accepts video.

[![Muse Glimmer 1.5 (30B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-1-5-30b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-1-5-30b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 29.6B parameters (including perception encoder) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 202,048 (~202k) |
| License | Apache License 2.0 |
| Model release date | 2026-12-18 |
| Decoder type | Dense |
| Attention | Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention |
| Layer mix | 39 sliding-window + 13 global gated GQA |
| KV cache / token (bf16) | 52 KiB · Low |
| Key detail | Each group of 4 layers starts with 3 layers that use RoPE and a 2,048-token sliding window. The 4th layer attends to the full sequence without positional embeddings. |
| Implementation note | The 52 KiB per token includes all 52 layers. Once the sliding windows fill up, only the 13 global layers need more space. With a rolling cache, each additional token then adds 13 KiB in BF16. ([Meta's architecture overview](https://dev.meta.ai/docs/muse-glimmer#architecture)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Meta lists public data, third-party data, and data from its products and services. The model card gives no pretraining token count. ([Muse Glimmer 1.5 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#muse-glimmer-15-model-overview)) |
| Post-training methods | Distillation Meta distilled Muse Glimmer 1.5 from Muse Wonder. For the INT4 and NVFP4 versions, Meta used quantization-aware distillation from the BF16 model. ([Meta's comparison of Muse Glimmer versions](https://dev.meta.ai/docs/muse-glimmer), [Quantized checkpoints](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#optimized-for-local-deployments)) |
| AA Intelligence Index v5.1 | Total score 31.0 Knowledge Work 51.2 Coding 29.7 Science 11.5 General 31.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)
- [Technical report](https://research.meta.ai/static/muse-glimmer-1-5-evaluation-methodology)
- [Model license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE)
- [Estimate memory for Muse Glimmer 1.5 30B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=muse-glimmer-1-5-30b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html#measured-ram-and-speed)

---
Source: [Muse Glimmer 1.5 (30B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-1-5-30b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
