# MiniMax M3 (428B)

**MiniMax** · Released 2026-06-13 · #82 of 152 (oldest → newest)

> Native multimodal MiniMax model that adds sparse attention to an M2-style MoE backbone for 1M-token context.

[![MiniMax M3 (428B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m3.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m3.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 428B total, 23B active (5.4% active) |
| Context (tokens) | 1,048,576 |
| License | MiniMax Community License |
| Model release date | 2026-06-13 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and MiniMax Sparse Attention |
| Layer mix | 3 full GQA + 57 MiniMax Sparse Attention |
| KV cache / token (bf16) | 120 KiB · Moderate |
| Key detail | Uses three dense prefix layers, then 57 sparse-attention MoE layers with 128 routed experts and 4 routed plus 1 shared expert active per token. The configuration lists seven MTP modules. MiniMax omitted their weights from this release. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The release describes native multimodal pretraining but gives no token total for the production 428B model. ([MiniMax M3 release](https://www.minimax.io/blog/minimax-m3)) |
| Post-training methods | RL, Rejection sampling Proof and verifier experts use RL with generative judges. Rejection-sampled fine-tuning trains a repair expert. These experts enter M3's merged training; the complete recipe is unspecified. ([MiniMax MaxProof training details](https://www.minimax.io/blog/minimax-maxproof-math-proof-evolution)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 14.6 Science N/A General 26.1 |
| AA Intelligence Index v5.0.2 | Total score 19.0 Knowledge Work 23.9 Coding 14.6 Science 11.5 General 26.1 |
| AA Intelligence Index v4.3.2 | Total score 29.2 General 36.3 Scientific 21.3 Coding 24.6 Agents 30.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.13392)
- [Model license](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)
- [Estimate memory for MiniMax M3 428B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m3-428b)

---
Source: [MiniMax M3 (428B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m3-428b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
