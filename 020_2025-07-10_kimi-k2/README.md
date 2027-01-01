# Kimi K2 (1T)

**Moonshot AI** · Released 2025-07-10 · #20 of 152 (oldest → newest)

> Trillion-parameter Moonshot model that essentially scales the DeepSeek V3 recipe upward.

[![Kimi K2 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-1-trillion.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-1-trillion.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 32B active (3.2% active) |
| Context (tokens) | 131,072 |
| License | Modified MIT License |
| Model release date | 2025-07-10 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | More experts and fewer MLA heads than DeepSeek V3. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 15.5T tokens Total tokens used to pretrain the released Kimi K2 base. ([Technical report](https://arxiv.org/html/2507.20534v1)) |
| Post-training methods | SFT, RLVR Kimi-K2-Instruct uses SFT and RL with verifiable rewards, plus self-critique rubric rewards for open-ended tasks. The gallery architecture is shared with the base model. ([Technical report](https://arxiv.org/html/2507.20534v1)) |
| AA Intelligence Index v4.3.2 | Total score 12.7 General N/A Scientific 3.7 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A78-kimi-k2-and-kimi-k2-thinking)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2507.20534)
- [Model license](https://huggingface.co/moonshotai/Kimi-K2-Base/blame/main/LICENSE)
- [Estimate memory for Kimi K2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k2)

---
Source: [Kimi K2 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
