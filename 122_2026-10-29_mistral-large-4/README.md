# Mistral Large 4 (1T)

**Mistral AI** · Released 2026-10-29 · #122 of 152 (oldest → newest)

> Mistral's trillion-parameter multimodal MoE combines MLA with sparse token selection and cross-layer KV sharing.

[![Mistral Large 4 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-large-4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-large-4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 52B active (5.2% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 204,800 |
| License | Mistral Ecosystem Open-Weight License |
| Model release date | 2026-10-29 |
| Decoder type | Sparse MoE |
| Attention | MLA with modified DeepSeek Sparse Attention, index reuse, and KV sharing |
| Layer mix | 72 MLA/DSA |
| KV cache / token (bf16) | 80.75 KiB · Moderate |
| Key detail | Selects the top 2,048 tokens, reuses sparse indices across layers, and alternates three LeRoPE layers with one NoPE layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The technical report describes two multilingual multimodal pretraining phases but gives no total token count. ([Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)) |
| Post-training methods | SFT, RLVR Supervised fine-tuning followed by RL using executable task verification, alongside learned and model-judged rewards. ([Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)) |
| AA Intelligence Index v5.1 | Total score 24.4 Knowledge Work 43.5 Coding 18.9 Science 3.4 General 31.7 |
| AA Intelligence Index v5.0.2 | Total score 26.1 Knowledge Work 40.5 Coding 18.9 Science 13.4 General 31.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json)
- [Technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)
- [Model license](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/LICENSE)
- [Estimate memory for Mistral Large 4](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-large-4)

---
Source: [Mistral Large 4 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-large-4/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
