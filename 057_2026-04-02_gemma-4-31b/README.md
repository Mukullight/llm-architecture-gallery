# Gemma 4 (31B)

**Google** · Released 2026-04-02 · #57 of 152 (oldest → newest)

> Dense Gemma 4 scales the family to a 256K-context multimodal checkpoint without changing the core local-global recipe much.

[![Gemma 4 (31B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-31b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-31b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30.7B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 50 sliding-window + 10 global |
| KV cache / token (bf16) | 850 KiB (compact global K=V layout) · Very high |
| Key detail | Carries Gemma's unusual pre/post-norm stack into a larger 31B dense model with 256K context. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 13.9 General N/A Scientific 5.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 31B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-31b)

---
Source: [Gemma 4 (31B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-31b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
