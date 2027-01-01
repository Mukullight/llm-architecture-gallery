# INTELLECT-3 (106B)

**Prime Intellect** · Released 2025-11-26 · #34 of 152 (oldest → newest)

> Large-scale RL post-training of GLM-4.5-Air that keeps the compact 106B sparse MoE backbone intact.

[![INTELLECT-3 (106B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/intellect-3.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/intellect-3.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 106B total, 12B active (11.3% active) |
| Context (tokens) | 131,072 in config |
| License | MIT License |
| Model release date | 2025-11-26 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 46 GQA |
| KV cache / token (bf16) | 184 KiB · High |
| Key detail | Prime Intellect kept GLM-4.5-Air's 46 decoder layers for SFT and RL. The released checkpoint omits the base model's MTP head. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Post-trained from GLM-4.5-Air-Base. A pretraining-token total for that Air base is not disclosed in the checked sources. ([Technical report](https://arxiv.org/html/2512.16144v1), [Model card](https://huggingface.co/zai-org/GLM-4.5-Air-Base)) |
| Post-training methods | SFT, RLVR Two SFT phases are followed by large-scale RL with verifiable rewards across reasoning and agentic tasks. ([Technical report](https://arxiv.org/html/2512.16144v1)) |
| AA Intelligence Index v4.3.2 | Total score 10.6 General N/A Scientific 6.7 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/PrimeIntellect/INTELLECT-3/blob/main/config.json)
- [Technical report](https://storage.googleapis.com/intellect-3-paper/INTELLECT_3_Technical_Report.pdf)
- [Model license](https://huggingface.co/PrimeIntellect/INTELLECT-3/blob/main/README.md)
- [Estimate memory for INTELLECT-3](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=intellect-3)

---
Source: [INTELLECT-3 (106B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/intellect-3/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
