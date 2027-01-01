# AliceAI-Foundation (80B-A3B-Base)

**Yandex** · Released 2026-09-21 · #105 of 152 (oldest → newest)

> Yandex's AliceAI base model repeats a group of three Kimi Delta Attention layers and one gated grouped-query attention layer 12 times. All 48 layers use a mixture of experts.

[![AliceAI-Foundation (80B-A3B-Base) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/aliceai-foundation-80b-a3b-base.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/aliceai-foundation-80b-a3b-base.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 80B total, 3B active (3.8% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 129,024 |
| License | Apache License 2.0 |
| Model release date | 2026-09-21 |
| Decoder type | Sparse hybrid |
| Attention | Kimi Delta Attention and gated GQA with 16 query heads and 2 KV heads |
| Layer mix | 36 Kimi Delta Attention + 12 gated GQA, plus 1 MTP layer |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Block Attention Residuals let each group of layers learn how much to draw from earlier blocks. Each MoE layer selects 10 of 512 routed experts and one shared expert per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 18.07T tokens across four stages General pretraining used 17.5T tokens. Two context-extension stages added 50B and 240B tokens, followed by 280B tokens of reasoning and agent data. ([Technical report, training stages](https://arxiv.org/html/2611.34529v1#S4.SS1)) |
| Post-training methods | None (base model) Yandex released the pretrained base checkpoint. Reasoning traces and tool-use examples were part of pretraining. ([Yandex release announcement](https://www.yandex.com/company/news/2026-09-21)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2611.34529)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for AliceAI-Foundation 80B-A3B-Base](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=aliceai-foundation-80b-a3b-base)

---
Source: [AliceAI-Foundation (80B-A3B-Base) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/aliceai-foundation-80b-a3b-base/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
