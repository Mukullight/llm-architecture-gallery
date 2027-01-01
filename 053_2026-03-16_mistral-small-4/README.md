# Mistral Small 4 (119B)

**Mistral AI** · Released 2026-03-16 · #53 of 152 (oldest → newest)

> Multimodal Mistral Small refresh that jumps from the older dense 24B stack to an MLA-based sparse MoE design.

[![Mistral Small 4 (119B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-small-4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-small-4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 119B total, 6.63B active (5.6% active) |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-03-16 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 36 MLA |
| KV cache / token (bf16) | 22.5 KiB · Very low |
| Key detail | Uses 128 experts with 4 routed plus 1 shared expert active per token while unifying instruct, reasoning, and vision. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report the pretraining-token total. ([Mistral Small 4 model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)) |
| Post-training methods | Not disclosed The model card describes hybrid reasoning and instruction following but does not identify the post-training methods. ([Mistral Small 4 model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.0 Science N/A General 17.0 |
| AA Intelligence Index v5.0.2 | Total score 4.3 Knowledge Work 0.2 Coding 0.0 Science 0.0 General 17.0 |
| AA Intelligence Index v4.3.2 | Total score 11.3 General 21.1 Scientific 5.1 Coding 19.4 Agents 0.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/blob/main/config.json)
- [Technical report](https://mistral.ai/news/mistral-small-4)
- [Model license](https://mistral.ai/news/mistral-small-4)
- [Estimate memory for Mistral Small 4](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-small-4)

---
Source: [Mistral Small 4 (119B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-small-4/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
