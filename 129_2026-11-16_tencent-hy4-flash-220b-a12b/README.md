# Tencent Hy4-flash (220B-A12B)

**Tencent** · Released 2026-11-16 · #129 of 152 (oldest → newest)

> Hy4-flash combines a 155.5B backbone with 63.5B parameters in Engram tables. Four layers look up learned vectors for pairs and triples of consecutive tokens.

[![Tencent Hy4-flash (220B-A12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-flash-220b-a12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-flash-220b-a12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 |
| License | Tencent Hy License |
| Model release date | 2026-11-16 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with 512-token sliding windows and IndexPool, a variant of DeepSeek Sparse Attention |
| Layer mix | 2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA) |
| KV cache / token (bf16) | 14.25 KiB (growing global cache only) · Very low |
| Key detail | Each LatentMoE layer routes a 1,536-dimensional projection to 16 of 512 experts. A shared expert processes the full 3,072-dimensional input. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Tencent reports using synthetic instruction examples during mid-training. The model card gives no pretraining token count. ([Model card, pretrained model capability](https://huggingface.co/tencent/Hy4-flash#pretrained-model-capability)) |
| Post-training methods | Distillation, RL Tencent distilled Hy4 into Hy4-flash and used reinforcement learning to shorten responses. ([Model card, cost and training](https://huggingface.co/tencent/Hy4-flash)) |
| AA Intelligence Index v5.1 | Total score 22.3 Knowledge Work 44.2 Coding 18.8 Science 3.0 General 22.8 |
| AA Intelligence Index v5.0.2 | Total score 24.3 Knowledge Work 40.6 Coding 18.8 Science 15.0 General 22.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4-flash/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4-flash 220B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-flash-220b-a12b)

---
Source: [Tencent Hy4-flash (220B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-flash-220b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
