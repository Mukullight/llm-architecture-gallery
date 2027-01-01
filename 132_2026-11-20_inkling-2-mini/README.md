# Inkling 2 Mini (26.4B)

**Thinking Machines Lab** · Released 2026-11-20 · #132 of 152 (oldest → newest)

> Inkling 2 Mini runs its middle 12 layers three times with shared weights. The first and last six layers each run once, giving 48 layer applications per token from 24 distinct layers.

[![Inkling 2 Mini (26.4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling-2-mini.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 26.4B total, 3.4B unique active (12.9% active), 5.4B weight activations per token |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (padded to 201,024) |
| License | Apache License 2.0 |
| Model release date | 2026-11-20 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with learned relative-position bias, 24 query heads, and 8 KV heads |
| Layer mix | 5 sliding-window (1,024 tokens) + 1 global GQA per block |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | All three passes start from the output of layers 1–6. Passes two and three also receive a gated message from the previous pass. Each MoE layer selects 8 of 128 experts per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1T tokens after expert pruning During mid-training, each layer went from 384 experts to 128. The remaining experts trained on 1T tokens distilled from a larger Inkling model. The full pretraining token count is undisclosed. ([Pruning and healing](https://thinkingmachines.ai/news/inkling-2-mini/#pruning-and-healing)) |
| Post-training methods | SFT, RL, Distillation Supervised fine-tuning was followed by 2.2T tokens of RL over 2,000 steps. The team also used on-policy distillation for alignment. ([Training overview](https://thinkingmachines.ai/news/inkling-2-mini/#training-inkling-2-mini)) |
| AA Intelligence Index v5.1 | Total score 19.0 Knowledge Work 36.9 Coding 11.3 Science 0.9 General 27.0 |
| AA Intelligence Index v5.0.2 | Total score 20.1 Knowledge Work 34.6 Coding 11.3 Science 7.7 General 27.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Attention Residuals](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/model-card/inkling-2-mini/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling 2 Mini](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling-2-mini)

---
Source: [Inkling 2 Mini (26.4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
