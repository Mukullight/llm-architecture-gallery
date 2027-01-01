# OLMo 3 (7B)

**Ai2** · Released 2025-11-20 · #33 of 152 (oldest → newest)

> New transparent Allen AI model that keeps OLMo's post-norm flavor while modernizing context handling.

[![OLMo 3 (7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/olmo-3-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 7B parameters |
| Context (tokens) | 65,536 |
| License | Apache License 2.0 |
| Model release date | 2025-11-20 |
| Decoder type | Dense |
| Attention | MHA with QK-Norm and 3:1 sliding-window/global attention |
| Layer mix | 24 sliding-window + 8 global |
| KV cache / token (bf16) | 512 KiB · Very high |
| Key detail | Retains post-norm, keeps MHA, and applies YaRN only on global layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6.08T tokens 5.93T initial pretraining, 100B mid-training, and 50B context-extension tokens. The 7B model uses no branch merging. ([OLMo 3 7B base model card](https://huggingface.co/allenai/Olmo-3-1025-7B)) |
| Post-training methods | SFT, DPO, RLVR The released Think and Instruct counterparts use SFT, DPO, and RLVR. The Base checkpoint itself has no post-training. ([OLMo 3 7B base model card](https://huggingface.co/allenai/Olmo-3-1025-7B)) |
| AA Intelligence Index v4.3.2 | Total score 5.2 General N/A Scientific 2.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [MHA](https://sebastianraschka.com/llm-architecture-gallery/mha/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A715-olmo-3-thinking)
- [Model configuration](https://huggingface.co/allenai/Olmo-3-1025-7B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2512.13961)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/13_olmo3)
- [Model license](https://huggingface.co/allenai/Olmo-3-1025-7B/blob/main/README.md)
- [Estimate memory for OLMo 3 7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=olmo-3-7b)

---
Source: [OLMo 3 (7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/olmo-3-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
