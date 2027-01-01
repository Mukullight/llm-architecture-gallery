# Tencent Hy4 (770B-A49B)

**Tencent** · Released 2026-11-20 · #133 of 152 (oldest → newest)

> Tencent Hy4 770B-A49B combines gated DeepSeek Sparse Attention with four-stream identity Hyper-Connections (iHC). After one dense layer, each of the next 77 layers activates 8 of 256 routed experts and one shared expert per token.

[![Tencent Hy4 (770B-A49B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-770b-a49b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-770b-a49b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 770B backbone, 49B active (6.4% active), plus a 3.3B DFly2 drafter |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 (~121k) |
| License | Tencent Hy License 1.0 |
| Model release date | 2026-11-20 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with DeepSeek Sparse Attention and cross-layer index reuse (IndexCache) |
| Layer mix | 78 gated MLA/DSA layers (1 dense FFN + 77 MoE) |
| KV cache / token (bf16) | 93 KiB · Moderate |
| Key detail | The five-layer DFly2 drafter reuses both the backbone's KV cache and the token positions selected by its top-2,048 sparse attention indexer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Tencent reports using synthetic instruction data during mid-training. The model card gives no total token count. ([Model card](https://huggingface.co/tencent/Hy4#pretrained-model-capability)) |
| Post-training methods | RL The team used reinforcement learning for reasoning and long-horizon agent tasks. ([Core contributor's description of Hy4 post-training](https://xxzcc.github.io/), [Model card](https://huggingface.co/tencent/Hy4#key-improvements)) |
| AA Intelligence Index v5.1 | Total score 32.2 Knowledge Work 50.1 Coding 33.9 Science 9.5 General 35.3 |
| AA Intelligence Index v5.0.2 | Total score 34.6 Knowledge Work 45.8 Coding 33.9 Science 23.3 General 35.3 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4 770B-A49B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-770b-a49b)

---
Source: [Tencent Hy4 (770B-A49B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-770b-a49b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
