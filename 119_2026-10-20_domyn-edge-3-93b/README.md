# Domyn Edge (3.93B)

**Domyn** · Released 2026-10-20 · #119 of 152 (oldest → newest)

> Domyn Edge uses wider heads in its global attention layers. Domyn trained it on sequences up to 1,048,576 tokens and recommends 262,144 for inference.

[![Domyn Edge (3.93B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/domyn-edge-3-93b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/domyn-edge-3-93b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3.93B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 115,272 (~115k) |
| License | Apache License 2.0 |
| Model release date | 2026-10-20 |
| Decoder type | Dense |
| Attention | GQA with 32 query heads and 8 KV heads. Local layers use 64-dimensional heads with RoPE and look back 1,024 tokens. Global layers use 256-dimensional heads and NoPE. |
| Layer mix | 24 sliding-window + 12 global GQA |
| KV cache / token (bf16) | 144 KiB · Moderate |
| Key detail | The 2,560-wide decoder uses tied embeddings and a 9,728-wide SwiGLU feed-forward layer. Each block applies RMSNorm before and after both sublayers. QK-Norm learns a scale for keys only. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 13.03T tokens Domyn trained the base model from scratch in six stages on the Leonardo supercomputer. The first stage used an 8.44T-token mix of web, code, STEM, multilingual, and synthetic data. ([Domyn Edge base model card](https://huggingface.co/domyn/Domyn-Edge-Base#training), [Domyn Edge release announcement](https://www.domyn.com/blog/domyn-edge-compact-model-open)) |
| Post-training methods | SFT Domyn fine-tuned the separate Domyn Edge SFT checkpoint on math, code, tool use, and instruction following. Its supervised training included conversations up to 512k tokens long. ([Domyn Edge SFT model card](https://huggingface.co/domyn/Domyn-Edge-SFT)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://huggingface.co/domyn/Domyn-Edge-Base#model-summary)
- [Model configuration](https://huggingface.co/domyn/Domyn-Edge-Base/blob/main/config.json)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Domyn Edge 3.93B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=domyn-edge-3-93b)

---
Source: [Domyn Edge (3.93B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/domyn-edge-3-93b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
