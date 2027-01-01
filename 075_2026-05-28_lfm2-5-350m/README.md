# LFM2.5 (350M)

**Liquid AI** · Released 2026-05-28 · #75 of 152 (oldest → newest)

> Liquid AI's compact LFM2.5 model combines double-gated LIV convolution blocks with periodic GQA layers.

[![LFM2.5 (350M) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-350m.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-350m.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 350M parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 65,536 (~65k) |
| License | LFM Open License v1.0 |
| Model release date | 2026-05-28 |
| Decoder type | Dense hybrid |
| Attention | LIV convolution blocks plus GQA with QK-Norm |
| Layer mix | 10 LIV conv + 6 GQA |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | GQA appears in layers 3, 6, 9, 11, 13, and 15 of the 16-layer stack. The 4,608-wide feed-forward network follows each sequence mixer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28T tokens The pretraining budget was extended from 10T to 28T tokens. ([Model card](https://huggingface.co/LiquidAI/LFM2.5-350M), [Release post](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)) |
| Post-training methods | RL The release confirms large-scale multi-stage reinforcement learning without a complete breakdown of the alignment methods. ([Release post](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/config.json)
- [Technical report](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- [Model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/LICENSE)
- [Estimate memory for LFM2.5 350M](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm2-5-350m)

---
Source: [LFM2.5 (350M) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-350m/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
