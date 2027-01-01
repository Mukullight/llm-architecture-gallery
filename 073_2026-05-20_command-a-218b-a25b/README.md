# Command A+ (218B-A25B)

**Cohere** · Released 2026-05-20 · #73 of 152 (oldest → newest)

> Cohere's open sparse MoE model scales the Command A parallel transformer block to 218B total parameters while keeping 25B active per token.

[![Command A+ (218B-A25B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 218B total, 25B active/token (11.5% active) |
| Context (tokens) | 128K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-05-20 |
| Decoder type | Sparse MoE |
| Attention | 16:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 24 sliding-window + 8 global GQA/MoE |
| KV cache / token (bf16) | 128 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, which Cohere reports gives similar quality to a sequential block with better throughput. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report a pretraining token count. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| Post-training methods | Distillation Quantization-aware distillation (QAD) is confirmed for the W4A4 release. The broader alignment recipe is not disclosed. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| AA Intelligence Index v5.1 | Total score 5.9 Knowledge Work 0.2 Coding 0.2 Science 0.0 General 23.2 |
| AA Intelligence Index v5.0.2 | Total score 6.2 Knowledge Work 0.6 Coding 0.2 Science 1.0 General 23.2 |
| AA Intelligence Index v4.3.2 | Total score 13.1 General 26.4 Scientific 6.1 Coding 19.5 Agents 0.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/config.json)
- [Technical report](https://cohere.com/blog/command-a-plus)
- [Model license](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/README.md)
- [Estimate memory for Command A+ 218B-A25B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=command-a-218b-a25b)

---
Source: [Command A+ (218B-A25B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/command-a-218b-a25b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
