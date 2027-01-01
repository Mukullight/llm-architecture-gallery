# Qwen3.5 (397B)

**Alibaba Cloud** · Released 2026-02-16 · #49 of 152 (oldest → newest)

> Mainline Qwen refresh that brings the Next-style hybrid attention into the flagship series.

[![Qwen3.5 (397B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-5-397b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-5-397b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 397B total, 17B active (4.3% active) |
| Context (tokens) | 262,144 native (1,010,000 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2026-02-16 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 15 gated attention + 45 DeltaNet |
| KV cache / token (bf16) | 30 KiB · Low |
| Key detail | Turns the former Qwen3-Next side branch into the new core design with 512 experts and 17B active parameters. The checkpoint includes one MTP layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card describes multimodal pretraining without a token total. ([Model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) |
| Post-training methods | RL Large-scale RL across agent environments is confirmed; the card does not specify all post-training stages. ([Model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) |
| AA Intelligence Index v4.3.2 | Total score 21.4 General N/A Scientific 10.3 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A78-qwen35-and-the-continuation-of-hybrid-attention)
- [Model configuration](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/16_qwen3.5)
- [Model license](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE)
- [Estimate memory for Qwen3.5 397B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-5-397b)

---
Source: [Qwen3.5 (397B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
