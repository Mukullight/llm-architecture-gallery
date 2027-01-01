# Reflection Beam (501B)

**Reflection** · Released 2026-10-16 · #115 of 152 (oldest → newest)

> Text-only MoE decoder with three dense FFN layers followed by 49 expert layers. Each MoE layer activates 8 of 256 experts without a shared expert.

[![Reflection Beam (501B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/reflection-beam.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/reflection-beam.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 501.3B total, 23.4B active (4.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 151,936 (~152k) |
| License | Apache License 2.0 |
| Model release date | 2026-10-16 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and sliding-window/global attention |
| Layer mix | 43 sliding-window + 9 global GQA |
| KV cache / token (bf16) | 208 KiB · High |
| Key detail | Combines 512-token local RoPE attention with global NoPE and query scaling. Uses sandwich RMSNorm, depth-scaled residuals, and a final logit softcap of 30. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card describes the text/code corpus and mid-training sources without a token count. ([Model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B)) |
| Post-training methods | RL RL environments cover coding, agentic tasks, and STEM; the full recipe is not disclosed. ([Model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B)) |
| AA Intelligence Index v5.1 | Total score 15.4 Knowledge Work 27.7 Coding 4.3 Science 0.5 General 29.2 |
| AA Intelligence Index v5.0.2 | Total score 17.7 Knowledge Work 26.3 Coding 4.3 Science 10.9 General 29.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/main/config.json)
- [Model license](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/main/LICENSE)
- [Estimate memory for Reflection Beam 501B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=reflection-beam-501b)

---
Source: [Reflection Beam (501B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/reflection-beam-501b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
