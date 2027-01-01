# OLMo 3 (32B)

**Ai2** · Released 2025-11-20 · #32 of 152 (oldest → newest)

> Scaled-up OLMo 3 keeps the same block design but moves to grouped-query attention.

[![OLMo 3 (32B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-32b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-32b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 32B parameters |
| Context (tokens) | 65,536 |
| License | Apache License 2.0 |
| Model release date | 2025-11-20 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 48 sliding-window + 16 global |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | Keeps post-norm while scaling width and applying YaRN only on global layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 5.7T tokens per training branch 5.5T initial pretraining tokens, two 100B-token mid-training branches merged together, then 100B context-extension tokens. Aggregate training across both branches is 5.8T. ([OLMo 3 32B base model card](https://huggingface.co/allenai/Olmo-3-1125-32B)) |
| Post-training methods | SFT, DPO, RLVR The 32B Think release uses supervised fine-tuning, direct preference optimization, and verifiable-reward RL. ([OLMo 3 32B Think model card](https://huggingface.co/allenai/Olmo-3-32B-Think)) |
| AA Intelligence Index v4.3.2 | Total score 6.5 General N/A Scientific 3.2 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A715-olmo-3-thinking)
- [Model configuration](https://huggingface.co/allenai/Olmo-3-32B-Think/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2512.13961)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/13_olmo3)
- [Model license](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/README.md)
- [Estimate memory for OLMo 3 32B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmo-3-32b)

---
Source: [OLMo 3 (32B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-3-32b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
