# Qwen3.8-Flash-Next (125B-A6B)

**Alibaba Cloud** · Released 2026-08-26 · #102 of 152 (oldest → newest)

> Experimental vision-language MoE whose text backbone combines Gated DeltaNet, micro-block QSA, four-branch gated residuals, and n-gram embeddings; the figure omits the vision encoder and MTP head.

[![Qwen3.8-Flash-Next (125B-A6B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8-flash-next.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-8-flash-next.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 125B core, 6B active (4.8% active); plus 51B n-gram embeddings and 4B MTP |
| Context (tokens) | 262,144 native (1,000,000 with YaRN) |
| Vocabulary | 248,320 (~248k) |
| License | Qwen Community License 1.0 |
| Model release date | 2026-08-26 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and Qwen Sparse Attention (QSA) |
| Layer mix | 12 QSA + 36 DeltaNet |
| KV cache / token (bf16) | 24 KiB · Very low |
| Key detail | Replaces full attention with micro-block QSA while using four gated residual branches and a layer-2 n-gram embedding with ~320M rows across 16 hash heads. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The architecture report gives proxy training budgets and relative savings, but no full-model token total. ([Architecture report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)) |
| Post-training methods | Not disclosed The model card confirms post-training without specifying its methods. ([Model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 26.0 Science N/A General 26.6 |
| AA Intelligence Index v5.0.2 | Total score 28.5 Knowledge Work 46.3 Coding 26.0 Science 14.1 General 26.6 |
| AA Intelligence Index v4.3.2 | Total score 39.8 General 35.8 Scientific 24.6 Coding 37.9 Agents 55.1 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [Qwen Sparse Attention](https://sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention/) · [Gated Residuals](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)
- [Technical report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf)
- [Model license](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
- [Estimate memory for Qwen3.8-Flash-Next 125B-A6B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-8-flash-next-125b-a6b)

---
Source: [Qwen3.8-Flash-Next (125B-A6B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-flash-next-125b-a6b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
