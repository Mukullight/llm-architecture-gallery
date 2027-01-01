# Sarvam (30B)

**Sarvam AI** · Released 2026-03-03 · #51 of 152 (oldest → newest)

> Reasoning-oriented Indian-language sparse MoE that keeps GQA at the smaller size.

[![Sarvam (30B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sarvam-30b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sarvam-30b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 2.4B active (8% active) |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2026-03-03 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 19 GQA |
| KV cache / token (bf16) | 19 KiB · Very low |
| Key detail | Large vocabulary and strong Indic language support paired with a reasoning-focused sparse MoE design. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 16T tokens Reported pretraining budget. ([Training overview](https://www.sarvam.ai/blogs/sarvam-30b-105b)) |
| Post-training methods | SFT, RLVR RL combines verifiable outcomes with rubric-based rewards, using asynchronous group-relative optimization. ([Training overview](https://www.sarvam.ai/blogs/sarvam-30b-105b)) |
| AA Intelligence Index v4.3.2 | Total score 6.6 General N/A Scientific 3.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A7update-1-sarvam-30b-and-105b-mar-6-2026)
- [Model configuration](https://huggingface.co/sarvamai/sarvam-30b/blob/main/config.json)
- [Technical report](https://www.sarvam.ai/blogs/sarvam-30b-105b)
- [Model license](https://huggingface.co/sarvamai/sarvam-30b/blob/main/README.md)
- [Estimate memory for Sarvam 30B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=sarvam-30b)

---
Source: [Sarvam (30B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/sarvam-30b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
