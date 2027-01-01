# Step-5 Preview (600B)

**StepFun** · Released 2026-09-20 · #104 of 152 (oldest → newest)

> StepFun's 92-layer MoE pairs 512-token sliding-window attention with sparse GQA for a 1M-token context window; the figure shows the text decoder.

[![Step-5 Preview (600B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/step-5.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/step-5.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 600B total, 27B active (4.5% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 128,896 (~129k) |
| License | N/A |
| Model release date | 2026-09-20 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and 3:1 sliding-window/sparse attention |
| Layer mix | 69 sliding-window + 23 sparse GQA + 3 MTP layers |
| KV cache / token (bf16) | N/A |
| Key detail | Uses top-512 sparse indexing with block size 8, 352 routed experts with 8 active plus one shared expert, and MTP-3. The first three and final backbone layers use dense FFNs with intermediate size 13,824. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The official training overview does not report a pretraining token count. ([Training overview](https://platform.stepfun.ai/blog/inside-step-5-preview)) |
| Post-training methods | SFT, RLVR The overview identifies SFT and agentic RL with verifiable environments, outcome rewards, and a learned critic. ([Training overview](https://platform.stepfun.ai/blog/inside-step-5-preview)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 20.5 Science N/A General 38.0 |
| AA Intelligence Index v5.0.2 | Total score 28.5 Knowledge Work 40.8 Coding 20.5 Science 14.4 General 38.0 |
| AA Intelligence Index v4.3.2 | Total score 43.7 General 43.0 Scientific 33.7 Coding 46.1 Agents 49.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/SHSLab/Step-5-Preview-BF16/blob/main/config.json)
- [Technical report](https://www.stepfun.com/step-5-preview)
- [Estimate memory for Step-5 Preview 600B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=step-5-preview-600b)

---
Source: [Step-5 Preview (600B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/step-5-preview-600b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
