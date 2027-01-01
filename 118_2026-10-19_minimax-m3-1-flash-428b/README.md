# MiniMax M3.1-Flash (428B)

**MiniMax** · Released 2026-10-19 · #118 of 152 (oldest → newest)

> MiniMax M3 successor with sparse attention in all 60 decoder layers, quantization-aware training, and a DSpark draft head for speculative decoding.

[![MiniMax M3.1-Flash (428B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m3.1-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m3.1-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 428B total, 23B active (5.4% active) |
| Context (tokens) | 1,048,576 |
| License | MiniMax Community License |
| Model release date | 2026-10-19 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and MiniMax Sparse Attention |
| Layer mix | 60 MiniMax Sparse Attention; 3 dense FFN + 57 MoE |
| KV cache / token (bf16) | 120 KiB · Moderate |
| Key detail | All 60 layers use sparse attention; the first 3 retain dense FFNs, while the remaining 57 route to 4 of 128 experts plus 1 shared expert per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No pretraining total is given. The release's 200T-token figure describes anonymous serving usage. ([MiniMax M3.1 Flash release](https://www.minimax.io/blog/minimax-m31f), [MiniMax M3.1 Flash model card](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)) |
| Post-training methods | Not disclosed The release and model card do not specify the instruction-tuning or reinforcement-learning recipe. ([MiniMax M3.1 Flash release](https://www.minimax.io/blog/minimax-m31f), [MiniMax M3.1 Flash model card](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 22.8 Science N/A General 30.5 |
| AA Intelligence Index v5.0.2 | Total score 29.1 Knowledge Work 47.9 Coding 22.8 Science 15.0 General 30.5 |
| AA Intelligence Index v4.3.2 | Total score 42.7 General 40.1 Scientific 35.1 Coding 39.6 Agents 52.4 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.13392)
- [Model license](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/LICENSE)
- [Estimate memory for MiniMax M3.1-Flash 428B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m3-1-flash-428b)

---
Source: [MiniMax M3.1-Flash (428B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m3-1-flash-428b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
