# Kimi K2.7 Code (1T)

**Moonshot AI** · Released 2026-06-12 · #81 of 152 (oldest → newest)

> Coding-focused K2.6 successor that keeps the same 1T sparse MoE text backbone and emphasizes long-horizon software engineering agents.

[![Kimi K2.7 Code (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-7-code.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-7-code.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 32B active (3.2% active) |
| Context (tokens) | 262,144 |
| License | Modified MIT License |
| Model release date | 2026-06-12 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Keeps the Kimi K2.5/K2.6 text architecture and shifts the release focus toward coding-agent workflows. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The release card does not disclose a version-specific pretraining-token total. ([Model card](https://huggingface.co/moonshotai/Kimi-K2.7-Code)) |
| Post-training methods | Not disclosed The release card does not specify the post-training methods used for this checkpoint. ([Model card](https://huggingface.co/moonshotai/Kimi-K2.7-Code)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 17.9 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 25.8 General 33.1 Scientific 22.5 Coding 24.4 Agents 22.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/main/config.json)
- [Technical report](https://huggingface.co/moonshotai/Kimi-K2.7-Code)
- [Model license](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/main/LICENSE)
- [Estimate memory for Kimi K2.7 Code](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k2-7-code)

---
Source: [Kimi K2.7 Code (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-7-code/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
