# Kimi K2.6 (1T)

**Moonshot AI** · Released 2026-04-20 · #62 of 152 (oldest → newest)

> Native-multimodal K2.5 successor that keeps the same 1T sparse MoE backbone while targeting stronger long-horizon coding, design, and agent orchestration.

[![Kimi K2.6 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-6.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-6.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 32B active (3.2% active) |
| Context (tokens) | 262,144 |
| License | Modified MIT License |
| Model release date | 2026-04-20 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Uses the same text architecture as Kimi K2.5, with the main change coming from the multimodal and agentic training recipe. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The version-specific model card and release post do not give a pretraining-token total. ([Model card](https://huggingface.co/moonshotai/Kimi-K2.6), [Release post](https://www.kimi.com/en/blog/kimi-k2-6)) |
| Post-training methods | Not disclosed The checked release sources describe capabilities without disclosing a version-specific post-training recipe. ([Model card](https://huggingface.co/moonshotai/Kimi-K2.6), [Release post](https://www.kimi.com/en/blog/kimi-k2-6)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 14.9 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 27.0 General 38.6 Scientific 22.7 Coding 26.0 Agents 19.1 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/config.json)
- [Technical report](https://www.kimi.com/blog/kimi-k2-6.html)
- [Model license](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/LICENSE)
- [Estimate memory for Kimi K2.6](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k2-6)

---
Source: [Kimi K2.6 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-6/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
