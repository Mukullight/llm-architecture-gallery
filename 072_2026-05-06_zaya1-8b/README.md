# ZAYA1-8B (8.4B)

**Zyphra** · Released 2026-05-06 · #72 of 152 (oldest → newest)

> Zyphra's compact reasoning MoE pairs CCA/GQA attention updates with top-1 routed expert FFN updates to keep fewer than 1B parameters active per token.

[![ZAYA1-8B (8.4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/zaya1-8b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/zaya1-8b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8.4B total, 760M active/token (9% active) |
| Context (tokens) | 131,072 |
| Vocabulary | 262,272 |
| License | Apache License 2.0 |
| Model release date | 2026-05-06 |
| Decoder type | Sparse MoE |
| Attention | CCA with 4:1 GQA, RoPE, and Q/K L2 norm |
| Layer mix | 40 CCA/GQA attention + 40 top-1 MoE FFN entries |
| KV cache / token (bf16) | 40 KiB · Low |
| Key detail | Key detail is CCA/GQA attention, which performs attention in a compressed latent space while keeping a 4:1 GQA layout. Sidenote: the config lists 80 alternating layer entries, equivalent to 40 CCA/GQA attention updates paired with 40 top-1 MoE FFN updates. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 12T tokens + 1.2T mid-training tokens Base phases consume 8T + 4T; 32K mid-training adds 1.2T. The separate SFT stage consumes 660B tokens. ([Technical report](https://arxiv.org/html/2605.05365v1)) |
| Post-training methods | SFT, RLVR, RLHF SFT, three verifiable reasoning RL stages, then behavioral RLHF for chat and instruction following. ([Technical report](https://arxiv.org/html/2605.05365v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CCA](https://sebastianraschka.com/llm-architecture-gallery/compressed-convolutional-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A74-compressed-convolutional-attention-zaya1-8b)
- [Model configuration](https://huggingface.co/Zyphra/ZAYA1-8B/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.05365)
- [Model license](https://huggingface.co/Zyphra/ZAYA1-8B/blob/main/README.md)
- [Estimate memory for ZAYA1-8B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=zaya1-8b)

---
Source: [ZAYA1-8B (8.4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/zaya1-8b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
