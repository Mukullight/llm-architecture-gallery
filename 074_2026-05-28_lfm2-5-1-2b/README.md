# LFM2.5 (1.2B)

**Liquid AI** · Released 2026-05-28 · #74 of 152 (oldest → newest)

> Liquid AI's 1.2B LFM2.5 model keeps the 16-layer hybrid LIV convolution and GQA stack at a wider hidden size.

[![LFM2.5 (1.2B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-1-2b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-1-2b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.2B parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 65,536 (~65k) |
| License | LFM Open License v1.0 |
| Model release date | 2026-05-28 |
| Decoder type | Dense hybrid |
| Attention | LIV convolution blocks plus GQA with QK-Norm |
| Layer mix | 10 LIV conv + 6 GQA |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | GQA appears in layers 3, 6, 9, 11, 13, and 15 of the 16-layer stack. Its feed-forward intermediate width is 8,192. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28T tokens Pretraining budget for the 1.2B base used by the Thinking checkpoint. ([Model card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking)) |
| Post-training methods | SFT, DPO, RLVR The Thinking variant uses SFT, DPO, and domain-specific RL with verifiable rewards; the final recipe also merges RL checkpoints. ([Release post](https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)) |
| AA Intelligence Index v4.3.2 | Total score 5.2 General N/A Scientific 3.1 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking/blob/main/config.json)
- [Technical report](https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)
- [Model license](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking/blob/main/LICENSE)
- [Estimate memory for LFM2.5 1.2B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm2-5-1-2b)

---
Source: [LFM2.5 (1.2B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-1-2b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
