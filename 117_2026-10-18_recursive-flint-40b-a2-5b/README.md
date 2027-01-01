# Recursive Flint (40B-A2.5B)

**Recursive** · Released 2026-10-18 · #117 of 152 (oldest → newest)

> Recursive's coding model uses two dense FFN layers followed by 47 MoE layers. The active-parameter count includes the output head.

[![Recursive Flint (40B-A2.5B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/recursive-flint.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/recursive-flint.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 39.8B total, 2.5B active (6.3% active) |
| Context (tokens) | 262,144 configured; 512k supported |
| Vocabulary | 150,144 |
| License | Apache License 2.0 |
| Model release date | 2026-10-18 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm, learned attention sinks, and sliding-window/global attention |
| Layer mix | 35 sliding-window + 14 global GQA |
| KV cache / token (bf16) | 98 KiB · Moderate |
| Key detail | Uses top-6 routing over 256 experts plus one shared expert, with RoPE in local layers, NoPE in global layers, and a local window covering the current token and 512 preceding tokens. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card describes training from scratch but omits the token count. ([Model card](https://huggingface.co/RecursiveSI/flint)) |
| Post-training methods | SFT, RL The card explicitly lists supervised fine-tuning and reinforcement learning after pretraining and mid-training. ([Model card](https://huggingface.co/RecursiveSI/flint)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/RecursiveSI/flint/blob/main/config.json)
- [Technical report](https://recursive.com/updates/introducing-recursive-flint)
- [Model license](https://huggingface.co/RecursiveSI/flint/blob/main/README.md)
- [Estimate memory for Recursive Flint 40B-A2.5B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=recursive-flint-40b-a2-5b)

---
Source: [Recursive Flint (40B-A2.5B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/recursive-flint-40b-a2-5b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
