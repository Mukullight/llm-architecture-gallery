# GPT-OSS (20B)

**OpenAI** · Released 2025-08-04 · #25 of 152 (oldest → newest)

> OpenAI's smaller open-weight MoE model favors width and alternating local/global attention.

[![GPT-OSS (20B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-20b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gpt-oss-20b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 21B total, 3.6B active (17.1% active) |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-08-04 |
| Decoder type | Sparse MoE |
| Attention | GQA with alternating sliding-window and global layers |
| Layer mix | 12 sliding-window + 12 global |
| KV cache / token (bf16) | 48 KiB · Low |
| Key detail | Wider and shallower than Qwen3, with attention bias and sink mechanisms. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Trillions of tokens; exact count undisclosed Text-only pretraining; no per-model token total is published. ([gpt-oss model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)) |
| Post-training methods | SFT, RL SFT followed by high-compute reasoning and tool-use RL, with deliberative alignment and instruction-hierarchy training. ([gpt-oss release](https://openai.com/index/introducing-gpt-oss/)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.4 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 9.0 General 12.8 Scientific 6.2 Coding 19.4 Agents 0.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A79-gpt-oss)
- [Model configuration](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)
- [Technical report](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)
- [Model license](https://huggingface.co/openai/gpt-oss-20b/blob/main/LICENSE)
- [Estimate memory for GPT-OSS 20B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gpt-oss-20b)

---
Source: [GPT-OSS (20B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-20b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
