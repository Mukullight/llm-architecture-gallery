# Gemma 4 (E4B)

**Google** · Released 2026-04-02 · #59 of 152 (oldest → newest)

> Larger Gemma 4 edge variant keeps the same multimodal hybrid recipe but doubles width and KV heads for a stronger 128K mobile checkpoint. Uses per-layer embeddings, which add small layer-specific token vectors without scaling the full compute path, so its compute footprint is closer to 4.5B than a full 8B dense model.

[![Gemma 4 (E4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters (4.5B effective) |
| Context (tokens) | 131,072 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, cross-layer KV sharing, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 35 sliding-window + 7 global |
| KV cache / token (bf16) | 56 KiB · Low |
| Key detail | The first 24 layers produce the KV cache for all 42 layers. Each layer uses 2 KV heads and a 10,240-wide GELU MLP. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 7.5 General N/A Scientific 2.6 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A71-reusing-kv-tensors-across-layers-to-shrink-the-cache-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/17_gemma4/standalone-gemma4-plus-kvcache.ipynb)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 E4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-e4b)

---
Source: [Gemma 4 (E4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
