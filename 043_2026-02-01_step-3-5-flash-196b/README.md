# Step 3.5 Flash (196B)

**StepFun** · Released 2026-02-01 · #43 of 152 (oldest → newest)

> Throughput-oriented MoE model that stays competitive with much larger DeepSeek-style systems.

[![Step 3.5 Flash (196B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/step-3-5-flash-196b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/step-3-5-flash-196b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 196B total, 11B active (5.6% active) |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-02-01 |
| Decoder type | Sparse MoE |
| Attention | GQA with 96 sliding-window and 64 global query heads, and 8 KV heads in each layer |
| Layer mix | 33 sliding-window + 12 global (+ 3 optional MTP layers) |
| KV cache / token (bf16) | 180 KiB · High |
| Key detail | Uses MTP-3 during both training and inference for unusually high throughput. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~17.6T tokens + 750B mid-training tokens Section 4.2 gives 14.6T + 3T pretraining tokens. The introduction's 17.2T figure conflicts with that detailed schedule. ([Technical report](https://arxiv.org/html/2602.10604v1)) |
| Post-training methods | SFT, RLVR, RLHF, Distillation Two-stage SFT, domain RL with verifiable and human-preference rewards, and self-distillation. ([Technical report](https://arxiv.org/html/2602.10604v1)) |
| AA Intelligence Index v4.3.2 | Total score 17.0 General N/A Scientific 13.4 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A73-stepfuns-step-35-flash-good-performance-at-great-tokenssec-throughput)
- [Model configuration](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.10604)
- [Model license](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/main/README.md)
- [Estimate memory for Step 3.5 Flash 196B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=step-3-5-flash-196b)

---
Source: [Step 3.5 Flash (196B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/step-3-5-flash-196b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
