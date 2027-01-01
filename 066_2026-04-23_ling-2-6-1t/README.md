# Ling 2.6 (1T)

**InclusionAI** · Released 2026-04-23 · #66 of 152 (oldest → newest)

> Ling 2.5 successor that keeps the Lightning Attention and MLA hybrid stack while adding an MTP layer for multi-token prediction.

[![Ling 2.6 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 63B active (6.3% active) |
| Context (tokens) | 262,144 |
| License | MIT License |
| Model release date | 2026-04-23 |
| Decoder type | Sparse hybrid |
| Attention | Lightning Attention plus MLA |
| Layer mix | 10 MLA + 70 Lightning Attention + 1 MTP layer |
| KV cache / token (bf16) | 11.25 KiB · Very low |
| Key detail | Keeps the 7:1 linear-attention/MLA ratio and adds one multi-token-prediction layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~9.6T additional tokens Architectural migration and continued pretraining from the Ling 2.0 base; the inherited base training is separate from this budget. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| Post-training methods | SFT, RLVR, Distillation SFT and specialist RL include verifiable reasoning and tool-use rewards. Specialist capabilities are then distilled into a unified Ling 2.6 model. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| AA Intelligence Index v4.3.2 | Total score 17.0 General N/A Scientific 4.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/config.json)
- [Technical report](https://huggingface.co/inclusionAI/Ling-2.6-1T)
- [Model license](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/README.md)
- [Estimate memory for Ling 2.6 1T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-2-6-1t)

---
Source: [Ling 2.6 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-6-1t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
