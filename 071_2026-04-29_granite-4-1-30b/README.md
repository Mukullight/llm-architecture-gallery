# Granite 4.1 (30B)

**IBM** · Released 2026-04-29 · #71 of 152 (oldest → newest)

> IBM's dense 30B Granite 4.1 model keeps a straightforward long-context GQA transformer stack and improves tool calling, instruction following, and chat behavior through post-training.

[![Granite 4.1 (30B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/granite-4.1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/granite-4.1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 100,352 |
| License | Apache License 2.0 |
| Model release date | 2026-04-29 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 64 GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | Uses a 4096-wide dense stack, 32 query heads, 8 KV heads, SwiGLU MLPs, shared input/output embeddings, and Granite-specific MuP scaling factors. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Approximately 15T tokens Multi-stage pretraining, including long-context extension. ([Granite 4.1 training details](https://huggingface.co/blog/ibm-granite/granite-4-1)) |
| Post-training methods | SFT, RLHF, RL SFT on about 4.1M examples, then multi-domain, chat RLHF, identity, and math RL using GRPO with DAPO loss. ([Granite 4.1 training details](https://huggingface.co/blog/ibm-granite/granite-4-1)) |
| AA Intelligence Index v4.3.2 | Total score 7.4 General N/A Scientific 2.1 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/ibm-granite/granite-4.1-30b/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/ibm-granite/granite-4-1)
- [Model license](https://huggingface.co/ibm-granite/granite-4.1-30b/blob/main/README.md)
- [Estimate memory for Granite 4.1 30B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=granite-4-1-30b)

---
Source: [Granite 4.1 (30B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/granite-4-1-30b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
