# Muse Spark Open (816B-A42B)

**Meta** · Released 2026-10-15 · #112 of 152 (oldest → newest)

> Meta's multimodal MoE model combines 62 latent-expert blocks with gated GQA, local-only RoPE, global NoPE, and learned residual gates; the figure focuses on the text decoder.

[![Muse Spark Open (816B-A42B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-spark-open.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-spark-open.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 816B total, 42B active (5.1% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 202,048 (~202k) |
| License | Muse Model License |
| Model release date | 2026-10-15 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention |
| Layer mix | 46 sliding-window + 16 global gated GQA |
| KV cache / token (bf16) | 248 KiB · High |
| Key detail | Selects 8 of 256 experts, compresses the expert path from 8,192 to 4,096 dimensions, normalizes each expert output before combining, and uses no shared expert. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card lists multimodal data sources but does not provide a training-set size or token total. ([Muse Spark Open model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)) |
| Post-training methods | Not disclosed Additional safety post-training is confirmed, but the model card does not specify SFT, preference-optimization, or RL methods. ([Muse Spark Open model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work 37.5 Coding 7.8 Science N/A General 41.7 |
| AA Intelligence Index v5.0.2 | Total score 24.9 Knowledge Work 37.1 Coding 7.8 Science 12.9 General 41.7 |
| AA Intelligence Index v4.3.2 | Total score 38.9 General 45.0 Scientific 29.4 Coding 33.3 Agents 42.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/config.json)
- [Model license](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/LICENSE.md)
- [Estimate memory for Muse Spark Open 816B-A42B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=muse-spark-open-816b-a42b)

---
Source: [Muse Spark Open (816B-A42B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/muse-spark-open-816b-a42b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
