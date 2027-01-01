# LongCat-Flash-Lite (68.5B-A3B)

**Meituan** · Released 2026-01-28 · #42 of 152 (oldest → newest)

> Meituan's LongCat-Next text backbone is a lightweight MoE that shifts a large share of parameters into N-gram embeddings while keeping sparse inference around 3B active parameters.

[![LongCat-Flash-Lite (68.5B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-flash-lite-68-5b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-flash-lite-68-5b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 68.5B total, ~3B active avg (4.4% active) |
| Context (tokens) | 256,000 |
| Vocabulary | 131,072 |
| License | MIT License |
| Model release date | 2026-01-28 |
| Decoder type | Sparse MoE |
| Attention | MLA with RoPE + NoPE |
| Layer mix | 14 logical layers / 28 MLA sublayers |
| KV cache / token (bf16) | 31.5 KiB · Low |
| Key detail | Uses N-gram embedding expansion, Shortcut MoE routing over 256 routed plus 128 zero/identity experts, and top-k 12 expert choices per token. One MTP layer can draft tokens for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 11T + 1.5T midtraining tokens 11T tokens of initial pretraining are followed by 1.5T tokens of midtraining and context extension, for 12.5T before SFT. ([Technical report](https://arxiv.org/html/2601.21204v1)) |
| Post-training methods | SFT The report states that the released chat model is supervised fine-tuned after pretraining and midtraining. ([Technical report](https://arxiv.org/html/2601.21204v1)) |
| AA Intelligence Index v4.3.2 | Total score 11.5 General N/A Scientific 2.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2601.21204)
- [Model license](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/main/README.md)
- [Estimate memory for LongCat-Flash-Lite 68.5B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=longcat-flash-lite-68-5b-a3b)

---
Source: [LongCat-Flash-Lite (68.5B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/longcat-flash-lite-68-5b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
