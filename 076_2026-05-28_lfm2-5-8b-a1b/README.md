# LFM2.5 (8B-A1B)

**Liquid AI** · Released 2026-05-28 · #76 of 152 (oldest → newest)

> Liquid AI's sparse LFM2.5 model combines LIV convolution, GQA, and MoE routing with 4 of 32 experts active per token.

[![LFM2.5 (8B-A1B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-8b-a1b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-8b-a1b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8.3B total, 1.5B active (18.1% active) |
| Context (tokens) | 128,000 |
| Vocabulary | 128,000 |
| License | LFM Open License v1.0 |
| Model release date | 2026-05-28 |
| Decoder type | Sparse hybrid |
| Attention | LIV convolution blocks plus GQA with QK-Norm and MoE |
| Layer mix | 18 LIV conv + 6 GQA + MoE FFNs |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | GQA appears in layers 3, 7, 11, 15, 19, and 22. The first two feed-forward networks are dense. Later layers activate 4 of 32 experts per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 38T tokens The release reports pretraining scaled from 12T to 38T tokens. It also describes 2T and 400B context-extension stages without clearly separating them from that total. ([Release post](https://www.liquid.ai/blog/lfm2-5-8b-a1b)) |
| Post-training methods | RL, Preference optimization Large-scale RL includes a targeted hallucination-reduction stage. A separate preference-optimization stage reduces reasoning loops; its objective is not named DPO. ([Release post](https://www.liquid.ai/blog/lfm2-5-8b-a1b)) |
| AA Intelligence Index v4.3.2 | Total score 7.2 General N/A Scientific 3.4 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/config.json)
- [Technical report](https://www.liquid.ai/blog/lfm2-5-8b-a1b)
- [Model license](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/LICENSE)
- [Estimate memory for LFM2.5 8B-A1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm2-5-8b-a1b)

---
Source: [LFM2.5 (8B-A1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-8b-a1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
