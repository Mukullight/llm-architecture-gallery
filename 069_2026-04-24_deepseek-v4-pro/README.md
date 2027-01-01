# DeepSeek V4-Pro (1.6T)

**DeepSeek** · Released 2026-04-24 · #69 of 152 (oldest → newest)

> DeepSeek's flagship V4 preview scales to 1.6T parameters and introduces compressed sparse attention plus manifold-constrained hyper-connections for million-token contexts.

[![DeepSeek V4-Pro (1.6T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-pro.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-pro.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.6T total, 49B active (3.1% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2026-04-24 |
| Decoder type | Sparse MoE |
| Attention | MLA-style CSA/HCA with mHC |
| Layer mix | 61 CSA/HCA |
| KV cache / token (bf16) | 9.6171875 KiB (growing global cache only) · Very low |
| Key detail | Uses 384 experts, 6 routed plus 1 shared expert per token, hash-based routing, compressed attention caches, and the V4 MTP path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 33T tokens Includes staged context extension to 1M tokens. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| Post-training methods | SFT, RLVR, RL, Distillation Domain experts receive SFT and GRPO, using verifiers and generative rewards, then are combined through on-policy distillation. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 26.6 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 36.0 General 34.4 Scientific 29.5 Coding 32.6 Agents 44.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A75-csahca-mhc-and-compressed-attention-caches-deepseek-v4)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.19348)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/LICENSE)
- [Estimate memory for DeepSeek V4-Pro](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-pro)

---
Source: [DeepSeek V4-Pro (1.6T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-pro/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
