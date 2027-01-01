# Motif 3 Beta (314B)

**Motif Technologies** · Released 2026-07-21 · #91 of 152 (oldest → newest)

> Large sparse MoE that combines Grouped Differential Latent Attention, per-expert PolyNorm, and modified mHC in a 53-layer decoder.

[![Motif 3 Beta (314B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/motif-3-beta.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/motif-3-beta.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 314B total, 13B active (4.1% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 220,160 (~220k) |
| License | Motif Technologies Non-Commercial License |
| Model release date | 2026-07-21 |
| Decoder type | Sparse MoE |
| Attention | GDLA with MLA-style latent projections, RoPE, and 3:1 sliding-window/full attention |
| Layer mix | 39 sliding-window + 14 full GDLA |
| KV cache / token (bf16) | 530 KiB · Very high |
| Key detail | Routes each token through 8 of 384 experts plus one shared expert, with per-expert PolyNorm and a 3:1 sliding-window/full GDLA pattern. A one-layer MTP head drafts candidate tokens for the decoder to verify. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed This is an intermediate beta checkpoint. The later Motif 3 report gives about 12.5T tokens for the final release, without a separate beta budget. ([Motif 3 Beta model card](https://huggingface.co/Motif-Technologies/Motif-3-Beta), [Motif 3 final-release report](https://arxiv.org/html/2608.09119v1)) |
| Post-training methods | Not disclosed The beta card gives no training recipe. The later final-release SFT and distillation pipeline is not explicitly attributed to this checkpoint. ([Motif 3 Beta model card](https://huggingface.co/Motif-Technologies/Motif-3-Beta), [Motif 3 final-release report](https://arxiv.org/html/2608.09119v1)) |
| AA Intelligence Index v4.3.2 | Total score 32.3 General N/A Scientific 23.2 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [PolyNorm](https://sebastianraschka.com/llm-architecture-gallery/polynorm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Motif-Technologies/Motif-3-Beta/blob/main/config.json)
- [Model license](https://huggingface.co/Motif-Technologies/Motif-3-Beta/blob/main/README.md#license)
- [Estimate memory for Motif 3 Beta](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=motif-3-beta)

---
Source: [Motif 3 Beta (314B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/motif-3-beta/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
