# North Mini Code (30B-A3B)

**Cohere** · Released 2026-06-05 · #80 of 152 (oldest → newest)

> Cohere's compact agentic coding MoE adapts the parallel Cohere2-MoE block to a 30B total, 3B active model.

[![North Mini Code (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 256K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-06-05 |
| Decoder type | Sparse MoE |
| Attention | 8:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 36 sliding-window + 13 global GQA/MoE |
| KV cache / token (bf16) | 98 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, with RoPE in sliding-window layers, NoPE in global layers, and top-8 routing over 128 experts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card and release article do not report a pretraining token count. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| Post-training methods | SFT, RLVR Two-stage cascaded SFT followed by asynchronous RL with verifiable rewards for coding agents. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| AA Intelligence Index v5.1 | Total score 3.3 Knowledge Work 0.6 Coding 0.1 Science 0.0 General 12.3 |
| AA Intelligence Index v5.0.2 | Total score 3.4 Knowledge Work 0.7 Coding 0.1 Science 0.4 General 12.3 |
| AA Intelligence Index v4.3.2 | Total score 9.9 General 15.9 Scientific 5.7 Coding 19.6 Agents 0.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)
- [Model license](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/README.md)
- [Estimate memory for North Mini Code 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=north-mini-code-30b-a3b)

---
Source: [North Mini Code (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/north-mini-code-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
