# Ornith 1.5 (35B-A3B)

**Ornith** · Released 2026-08-23 · #100 of 152 (oldest → newest)

> Uses the same sparse-hybrid decoder geometry as Qwen3.6 35B-A3B, paired with Ornith's self-improvement training recipe.

[![Ornith 1.5 (35B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ornith-1-5-35b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ornith-1-5-35b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 35B total, 3B active (8.6% active) |
| Context (tokens) | 262,144 native (1,000,000 with YaRN) |
| Vocabulary | 248,320 (~248k) |
| License | MIT License |
| Model release date | 2026-08-23 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and Gated Attention |
| Layer mix | 10 gated attention + 30 DeltaNet |
| KV cache / token (bf16) | 20 KiB · Very low |
| Key detail | Matches Qwen3.6 35B-A3B's 40-layer decoder geometry, with 256 routed experts, top-8 routing, and one shared expert. The checkpoint also includes one MTP layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card describes its Ornith 1.0 lineage but provides no inherited or additional pretraining-token total. ([Ornith 1.5 model card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)) |
| Post-training methods | RL GRPO-based self-improvement trains on generated tasks, scaffolds, and agent rollouts. Rewards include correctness on verifiable tasks and broader completion criteria. ([Ornith 1.5 training details](https://ornith.ai/ornith_1_5.html)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/config.json)
- [Technical report](https://ornith.ai/ornith_1_5.html)
- [Model license](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/README.md)
- [Estimate memory for Ornith 1.5 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ornith-1-5-35b-a3b)

---
Source: [Ornith 1.5 (35B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ornith-1-5-35b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
