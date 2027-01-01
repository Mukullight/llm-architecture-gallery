# Kimi Linear (48B-A3B)

**Moonshot AI** · Released 2025-10-30 · #31 of 152 (oldest → newest)

> Linear-attention hybrid that keeps a transformer backbone but replaces most full-attention layers.

[![Kimi Linear (48B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-linear-48b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-linear-48b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 48B total, 3B active (6.3% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2025-10-30 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Kimi Delta Attention and MLA |
| Layer mix | 7 MLA + 20 Kimi Delta Attention |
| KV cache / token (bf16) | 7.875 KiB · Very low |
| Key detail | The 20 KDA layers use channel-wise gating and kernel-4 ShortConv on Q, K, and V. The 7 MLA layers normalize the compressed KV latent and use NoPE. The decoder adds a residual after each sequence mixer and each MoE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 5.7T tokens Budget for the final released checkpoint; the report's 1.4T-token runs are architecture comparisons. ([Technical report](https://arxiv.org/html/2510.26692v1)) |
| Post-training methods | SFT, RL The Instruct variant uses multi-stage SFT followed by RL on math, code, and STEM tasks, with concurrent supervised training to preserve general capabilities. ([Technical report](https://arxiv.org/html/2510.26692v1)) |
| AA Intelligence Index v4.3.2 | Total score 7.3 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A7144-kimi-linear-vs-qwen3-next)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2510.26692)
- [Model license](https://github.com/MoonshotAI/Kimi-Linear)
- [Estimate memory for Kimi Linear 48B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-linear-48b-a3b)

---
Source: [Kimi Linear (48B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-linear-48b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
