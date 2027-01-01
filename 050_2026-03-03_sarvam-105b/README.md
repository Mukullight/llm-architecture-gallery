# Sarvam (105B)

**Sarvam AI** · Released 2026-03-03 · #50 of 152 (oldest → newest)

> Larger Sarvam variant keeps the sparse MoE layout but switches from GQA to MLA.

[![Sarvam (105B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sarvam-105b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sarvam-105b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 105B total, 10.3B active (9.8% active) |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2026-03-03 |
| Decoder type | Sparse MoE |
| Attention | MLA with KV LayerNorm and NoPE + RoPE |
| Layer mix | 32 MLA |
| KV cache / token (bf16) | 36 KiB · Low |
| Key detail | Large vocabulary and strong Indic language support carried into the larger MLA-based sparse MoE variant. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 12T tokens Reported pretraining budget. ([Training overview](https://www.sarvam.ai/blogs/sarvam-30b-105b)) |
| Post-training methods | SFT, RLVR RL combines verifiable outcomes with rubric-based rewards, using asynchronous group-relative optimization. ([Training overview](https://www.sarvam.ai/blogs/sarvam-30b-105b)) |
| AA Intelligence Index v4.3.2 | Total score 8.8 General N/A Scientific 5.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A7update-1-sarvam-30b-and-105b-mar-6-2026)
- [Model configuration](https://huggingface.co/sarvamai/sarvam-105b/blob/main/config.json)
- [Technical report](https://www.sarvam.ai/blogs/sarvam-30b-105b)
- [Model license](https://huggingface.co/sarvamai/sarvam-105b/blob/main/README.md)
- [Estimate memory for Sarvam 105B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=sarvam-105b)

---
Source: [Sarvam (105B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/sarvam-105b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
