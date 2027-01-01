# Gemma 4 (12B)

**Google** · Released 2026-06-03 · #78 of 152 (oldest → newest)

> Dense Gemma 4 12B Unified uses an encoder-free multimodal input path, while its text decoder keeps the 31B-style local-global attention recipe.

[![Gemma 4 (12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 12B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-06-03 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 40 sliding-window + 8 global |
| KV cache / token (bf16) | 330 KiB (compact global K=V layout) · Very high |
| Key detail | Figure shows the 48-layer text decoder; the full 12B Unified model also projects audio, image, and video inputs directly into the decoder input stream. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 9.4 General N/A Scientific 3.2 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)
- [Technical report](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-12b)

---
Source: [Gemma 4 (12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
