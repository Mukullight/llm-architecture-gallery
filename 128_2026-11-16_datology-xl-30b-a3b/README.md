# Datology XL (30B-A3B)

**DatologyAI** · Released 2026-11-16 · #128 of 152 (oldest → newest)

> Qwen3-style research model, included for its excellent technical report on data curation, optimization, and controlled training experiments.

[![Datology XL (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/datology-xl-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/datology-xl-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30.4B total, 3.26B active (10.7% active) |
| Context (tokens) | 65,536 |
| Vocabulary | 129,280 (~129k) |
| License | N/A |
| Model release date | 2026-11-16 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and RoPE |
| Layer mix | 48 GQA |
| KV cache / token (bf16) | 96 KiB · Moderate |
| Key detail | Uses Qwen3-30B-A3B's 48-layer backbone with 8 of 128 experts active per token, the DeepSeek V4 tokenizer, and AdamH optimization with explicit weight-norm constraints. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1T tokens XL curated model, pretrained from scratch on Datology-curated data. A further 10B tokens extend context from 8k to 64k. All token counts use the DeepSeek V4 tokenizer. ([Datology technical report](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf)) |
| Post-training methods | SFT, RLVR, Model merging About 20B SFT tokens, followed by four GRPO specialists for mathematics, code, instruction following, and tool use. The specialists are merged into one model. ([Datology technical report](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf#page=6)
- [Technical report](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf)
- [Estimate memory for Datology XL 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=datology-xl-30b-a3b)

---
Source: [Datology XL (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/datology-xl-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
