# OLMo 2 (7B)

**Ai2** · Released 2024-11-25 · #5 of 152 (oldest → newest)

> Transparent dense model that keeps classic MHA and pushes normalization changes for training stability.

[![OLMo 2 (7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-2-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-2-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 7B parameters |
| Context (tokens) | 4,096 |
| License | Apache License 2.0 |
| Model release date | 2024-11-25 |
| Decoder type | Dense |
| Attention | MHA with QK-Norm |
| Layer mix | 32 MHA |
| KV cache / token (bf16) | 512 KiB · Very high |
| Key detail | Uses inside-residual post-norm instead of the usual pre-norm layout. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 4.05T tokens per training branch 4T initial pretraining tokens, then three separate 50B-token mid-training branches whose weights are averaged. ([OLMo 2 technical report](https://arxiv.org/html/2501.00656v2)) |
| Post-training methods | SFT, DPO, RLVR The 7B Instruct release follows the Tulu 3 pipeline of supervised fine-tuning, direct preference optimization, and verifiable-reward RL. ([OLMo 2 technical report](https://arxiv.org/html/2501.00656v2)) |
| AA Intelligence Index v4.3.2 | Total score 5.6 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-olmo-2-summary)
- [Model configuration](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2501.00656)
- [Model license](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/main/README.md)
- [Estimate memory for OLMo 2 7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmo-2-7b)

---
Source: [OLMo 2 (7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-2-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
