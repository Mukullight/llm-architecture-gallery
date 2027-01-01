# DeepSeek V4-Flash (284B)

**DeepSeek** · Released 2026-04-24 · #68 of 152 (oldest → newest)

> DeepSeek's efficient V4 preview keeps the million-token architecture while reducing the MoE scale to 284B parameters and 13B active parameters.

[![DeepSeek V4-Flash (284B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 284B total, 13B active (4.6% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2026-04-24 |
| Decoder type | Sparse MoE |
| Attention | MLA-style CSA/HCA with mHC |
| Layer mix | 2 SWA-only + 21 CSA + 20 HCA |
| KV cache / token (bf16) | 6.71875 KiB (growing global cache only) · Very low |
| Key detail | Uses 256 experts, 6 routed plus 1 shared expert per token, hash-based routing, compressed attention, and the V4 MTP path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 32T tokens Includes staged context extension to 1M tokens. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| Post-training methods | SFT, RLVR, RL, Distillation Domain experts receive SFT and GRPO, using verifiers and generative rewards, then are combined through on-policy distillation. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 17.9 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 34.3 General 31.8 Scientific 27.6 Coding 31.2 Agents 43.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A75-csahca-mhc-and-compressed-attention-caches-deepseek-v4)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.19348)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/LICENSE)
- [Estimate memory for DeepSeek V4-Flash](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-flash)

---
Source: [DeepSeek V4-Flash (284B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
