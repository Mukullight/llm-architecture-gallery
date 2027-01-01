# Ling 2.5 (1T)

**InclusionAI** · Released 2026-02-15 · #48 of 152 (oldest → newest)

> Trillion-parameter long-context model that swaps DeltaNet for Lightning Attention.

[![Ling 2.5 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-5-1t.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-5-1t.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 63B active (6.3% active) |
| Context (tokens) | 256K native (1M with YaRN) |
| License | MIT License |
| Model release date | 2026-02-15 |
| Decoder type | Sparse hybrid |
| Attention | Lightning Attention plus MLA |
| Layer mix | 10 MLA + 70 Lightning Attention |
| KV cache / token (bf16) | 11.25 KiB · Very low |
| Key detail | Uses a 7:1 linear-attention/MLA ratio and a much larger 63B active path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 9T additional tokens Continued pretraining after retrofitting the Ling 2.0 base. The card separately describes a pretraining corpus expanded from 20T to 29T tokens. ([Model card](https://huggingface.co/inclusionAI/Ling-2.5-1T)) |
| Post-training methods | RL Reported methods include correctness and redundancy rewards, bidirectional RL feedback, and agentic RL in interactive environments. ([Model card](https://huggingface.co/inclusionAI/Ling-2.5-1T)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A79-ant-groups-ling-25-1t-with-lightning-attention)
- [Model configuration](https://huggingface.co/inclusionAI/Ling-2.5-1T/blob/main/config.json)
- [Model license](https://huggingface.co/inclusionAI/Ling-2.5-1T/blob/main/README.md)
- [Estimate memory for Ling 2.5 1T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-2-5-1t)

---
Source: [Ling 2.5 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-5-1t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
