# GPT-OSS (120B)

**OpenAI** · Released 2025-08-04 · #24 of 152 (oldest → newest)

> Larger gpt-oss variant keeps the same alternating-attention recipe as the 20B model.

[![GPT-OSS (120B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-120b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-120b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 117B total, 5.1B active (4.4% active) |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-08-04 |
| Decoder type | Sparse MoE |
| Attention | GQA with alternating sliding-window and global layers |
| Layer mix | 18 sliding-window + 18 global |
| KV cache / token (bf16) | 72 KiB · Low |
| Key detail | Shared architectural template scaled up for OpenAI's flagship open-weight release. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Trillions of tokens; exact count undisclosed Text-only pretraining; no per-model token total is published. ([gpt-oss model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)) |
| Post-training methods | SFT, RL SFT followed by high-compute reasoning and tool-use RL, with deliberative alignment and instruction-hierarchy training. ([gpt-oss release](https://openai.com/index/introducing-gpt-oss/)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.0 Science N/A General 12.8 |
| AA Intelligence Index v5.0.2 | Total score 3.8 Knowledge Work 0.9 Coding 0.0 Science 1.6 General 12.8 |
| AA Intelligence Index v4.3.2 | Total score 11.6 General 18.8 Scientific 10.4 Coding 17.0 Agents 1.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A79-gpt-oss)
- [Model configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- [Technical report](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)
- [Model license](https://huggingface.co/openai/gpt-oss-120b/blob/main/LICENSE)
- [Estimate memory for GPT-OSS 120B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gpt-oss-120b)

---
Source: [GPT-OSS (120B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-120b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
