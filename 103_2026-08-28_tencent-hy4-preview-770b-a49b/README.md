# Tencent Hy4-preview (770B-A49B)

**Tencent** · Released 2026-08-28 · #103 of 152 (oldest → newest)

> Tencent's 770B sparse MoE combines gated DeepSeek Sparse Attention, cross-layer index reuse, and four-stream identity Hyper-Connections.

[![Tencent Hy4-preview (770B-A49B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 770B backbone, 49B active (6.4% active); plus 10B MTP |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 (~121k) |
| License | Apache License 2.0 |
| Model release date | 2026-08-28 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with DeepSeek Sparse Attention and IndexCache |
| Layer mix | 78 gated MLA/DSA + 1 MTP layer |
| KV cache / token (bf16) | 93 KiB · Moderate |
| Key detail | Uses 256 routed experts with 8 routed plus 1 shared expert active per token, a top-2,048 DSA indexer, cross-layer index reuse, and four iHC residual streams. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The release card says training data was scaled up but does not give a token count. ([Model card](https://huggingface.co/tencent/Hy4-preview)) |
| Post-training methods | RL Core contributor Chenchen Zhang reports reinforcement-learning work on Hy4 preview. The full post-training recipe and reward types are not disclosed. ([Core contributor's project description](https://xxzcc.github.io/), [Model card](https://huggingface.co/tencent/Hy4-preview)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4-preview/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4-preview/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4-preview 770B-A49B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-preview-770b-a49b)

---
Source: [Tencent Hy4-preview (770B-A49B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-preview-770b-a49b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
