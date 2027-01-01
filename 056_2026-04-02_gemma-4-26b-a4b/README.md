# Gemma 4 (26B-A4B)

**Google** · Released 2026-04-02 · #56 of 152 (oldest → newest)

> Sparse Gemma 4 variant that keeps the local:global attention backbone while swapping dense FFNs for MoE layers.

[![Gemma 4 (26B-A4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-26b-a4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-26b-a4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 25.2B total, 3.8B active (15.1% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 25 sliding-window + 5 global |
| KV cache / token (bf16) | 212.5 KiB (compact global K=V layout) · High |
| Key detail | Uses 128 total experts with only 8 routed plus 1 shared expert active per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 13.1 General N/A Scientific 5.7 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 26B-A4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-26b-a4b)

---
Source: [Gemma 4 (26B-A4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-26b-a4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
