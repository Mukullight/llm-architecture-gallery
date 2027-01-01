# Tiny Aya (3.35B)

**Cohere** · Released 2026-02-13 · #47 of 152 (oldest → newest)

> Compact multilingual model from Cohere with a rare parallel transformer block.

[![Tiny Aya (3.35B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3.35B parameters |
| Context (tokens) | 8,192 |
| License | Creative Commons Attribution-NonCommercial 4.0 |
| Model release date | 2026-02-13 |
| Decoder type | Dense |
| Attention | GQA with 3:1 sliding-window attention |
| Layer mix | 27 sliding-window + 9 global |
| KV cache / token (bf16) | 72 KiB · Low |
| Key detail | Runs attention and the MLP in parallel while mixing RoPE with NoPE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens Pretraining budget for Tiny Aya Base. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| Post-training methods | SFT, Preference tuning, Model merging Global and regional variants add SFT; Global adds minimal preference tuning, and regional releases merge checkpoints. Tiny Aya Base precedes these stages. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.6 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A710-tiny-aya-a-335b-model-with-strong-multilingual-support)
- [Model configuration](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2603.11510)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/15_tiny-aya)
- [Model license](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/README.md)
- [Estimate memory for Tiny Aya 3.35B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tiny-aya-3-35b)

---
Source: [Tiny Aya (3.35B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tiny-aya-3-35b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
