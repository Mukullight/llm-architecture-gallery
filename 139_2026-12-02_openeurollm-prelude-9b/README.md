# OpenEuroLLM Prelude (9B)

**OpenEuroLLM** · Released 2026-12-02 · #139 of 152 (oldest → newest)

> Prelude is OpenEuroLLM’s first official base model. Its 36-layer dense decoder follows the Qwen3 architecture with grouped-query attention, QK-Norm, and SwiGLU.

[![OpenEuroLLM Prelude (9B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/openeurollm-prelude-9b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/openeurollm-prelude-9b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 9.095B total |
| Context (tokens) | 262,144 |
| Vocabulary | 262,145 |
| License | Apache License 2.0 |
| Model release date | 2026-12-02 |
| Decoder type | Dense |
| Attention | GQA with 32 query heads, 8 KV heads, and QK-Norm |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 144 KiB · Moderate |
| Key detail | Prelude pairs a 262,145-token vocabulary and untied embeddings with a 4,096-wide decoder and a 12,288-wide SwiGLU intermediate layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Approximately 10T tokens OpenEuroLLM trained the base model on Leonardo with a 4,096-token sequence length. The mix includes English, code, math, and text across the consortium’s 36 target languages. ([OpenEuroLLM Prelude announcement](https://openeurollm.eu/blog/prelude-announcement), [Prelude base model card](https://huggingface.co/openeurollm/prelude-base)) |
| Post-training methods | None (base model) This entry covers the base checkpoint. OpenEuroLLM released it without instruction tuning or alignment. ([OpenEuroLLM Prelude announcement](https://openeurollm.eu/blog/prelude-announcement)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/openeurollm/prelude-base/blob/main/config.json)
- [Technical report](https://openeurollm.eu/blog/prelude-announcement)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for OpenEuroLLM Prelude 9B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=openeurollm-prelude-9b)

---
Source: [OpenEuroLLM Prelude (9B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/openeurollm-prelude-9b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
