# Inkling (975B)

**Thinking Machines Lab** · Released 2026-07-15 · #87 of 152 (oldest → newest)

> Thinking Machines Lab's native multimodal model combines a 66-layer sparse MoE decoder with a 5:1 mix of local and global GQA.

[![Inkling (975B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/inkling.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 975B total, 41B active (4.2% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 200,058 (~200k) |
| License | Apache License 2.0 |
| Model release date | 2026-07-15 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and learned relative-position bias in a 5:1 sliding-window/global pattern |
| Layer mix | 55 sliding-window + 11 global GQA |
| KV cache / token (bf16) | 484 KiB · Very high |
| Key detail | Uses learned relative-position bias instead of RoPE and adds four short convolutions to each decoder layer. Thinking Machines also released eight MTP layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 45T tokens Multimodal pretraining on text, images, audio, and video. ([Training overview](https://thinkingmachines.ai/news/introducing-inkling/)) |
| Post-training methods | SFT, RL Synthetic-data SFT bootstrap followed by large-scale asynchronous RL across multiple domains. ([Training overview](https://thinkingmachines.ai/news/introducing-inkling/)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 3.0 Science N/A General 26.5 |
| AA Intelligence Index v5.0.2 | Total score 12.5 Knowledge Work 13.6 Coding 3.0 Science 7.2 General 26.5 |
| AA Intelligence Index v4.3.2 | Total score 25.0 General 36.4 Scientific 18.7 Coding 24.0 Agents 18.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/thinkingmachines/Inkling/blob/main/config.json)
- [Technical report](https://thinkingmachines.ai/news/introducing-inkling/)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for Inkling](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=inkling)

---
Source: [Inkling (975B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/inkling/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
