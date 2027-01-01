# Muse Glimmer (30B)

**Meta** · Released 2026-08-10 · #97 of 152 (oldest → newest)

> Meta's dense 29.6B multimodal model combines a 52-layer sandwich-norm decoder with gated GQA and a separate perception encoder; the figure focuses on the text backbone.

[![Muse Glimmer (30B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-30b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-30b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 29.6B parameters (including perception encoder) |
| Context (tokens) | 131,072+ |
| Vocabulary | 202,048 (~202k) |
| License | Apache License 2.0 |
| Model release date | 2026-08-10 |
| Decoder type | Dense |
| Attention | Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention |
| Layer mix | 39 sliding-window + 13 global gated GQA |
| KV cache / token (bf16) | 52 KiB · Low |
| Key detail | Applies RoPE only in 2,048-token local layers, uses NoPE in global layers, and gates the attention output before projection. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The report describes pretraining through logit co-distillation and later mid-training, but does not report total training tokens. ([Muse Glimmer technical report](https://arxiv.org/html/2610.24628v1)) |
| Post-training methods | SFT, Distillation, RL Supervised fine-tuning, on-policy distillation from Muse Spark, and reinforcement learning. ([Muse Glimmer technical report](https://arxiv.org/html/2610.24628v1)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 1.0 Science N/A General 18.1 |
| AA Intelligence Index v5.0.2 | Total score 6.3 Knowledge Work 3.4 Coding 1.0 Science 2.8 General 18.1 |
| AA Intelligence Index v4.3.2 | Total score 17.5 General 29.2 Scientific 12.3 Coding 22.7 Agents 5.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json)
- [Technical report](https://research.meta.ai/static/muse-glimmer-methodology)
- [Model license](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/LICENSE)
- [Estimate memory for Muse Glimmer 30B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=muse-glimmer-30b)

---
Source: [Muse Glimmer (30B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-30b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
