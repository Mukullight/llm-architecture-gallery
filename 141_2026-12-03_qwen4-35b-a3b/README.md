# Qwen4 (35B-A3B)

**Alibaba Cloud** · Released 2026-12-03 · #141 of 152 (oldest → newest)

> Qwen4 is a vision-language MoE. Its text decoder repeats three Gated DeltaNet layers followed by one Qwen Sparse Attention layer ten times. Each layer uses 8 of 256 routed experts and one shared expert per token.

[![Qwen4 (35B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen4-35b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen4-35b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 35B core, 3B active (8.6% active), plus 20B n-gram embeddings and 2B MTP |
| Context (tokens) | 1,048,576 native |
| Vocabulary | 248,320 (padded) |
| License | Apache License 2.0 |
| Model release date | 2026-12-03 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and Qwen Sparse Attention (QSA). QSA uses 16 query heads and 2 KV heads. |
| Layer mix | 30 Gated DeltaNet + 10 QSA |
| KV cache / token (bf16) | 20.625 KiB (main keys and values plus pooled indexer keys) · Very low |
| Key detail | Each gated residual read applies RMSNorm to the four residual branches before mixing them. At layer 2, bigram and trigram embeddings add information about nearby tokens. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Qwen confirms pretraining. The token count for this checkpoint is undisclosed. ([Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)) |
| Post-training methods | Not disclosed Qwen identifies the released weights as post-trained. The model card does not specify the methods. ([Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)) |
| AA Intelligence Index v5.1 | Total score 23.9 Knowledge Work 45.7 Coding 18.1 Science 4.0 General 27.9 |
| AA Intelligence Index v5.0.2 | Total score 24.7 Knowledge Work 44.3 Coding 18.1 Science 8.5 General 27.9 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [Qwen Sparse Attention](https://sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention/) · [Gated Residuals](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)
- [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- [Estimate memory for Qwen4 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen4-35b-a3b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html#measured-ram-and-speed)

---
Source: [Qwen4 (35B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
