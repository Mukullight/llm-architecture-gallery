# Nous Research Arete (27B)

**Nous Research** · Released 2026-11-06 · #126 of 152 (oldest → newest)

> Nous Research's supervised fine-tune of Qwen3.8-27B. The vision encoder was retained and frozen during text-only fine-tuning; the figure shows the language backbone.

[![Nous Research Arete (27B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nous-research-arete-27b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nous-research-arete-27b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 27B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 248,320 (~248k) |
| License | Apache License 2.0 |
| Model release date | 2026-11-06 |
| Decoder type | Dense hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 16 gated attention + 48 DeltaNet |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Retains Qwen3.8-27B's 64-layer hybrid decoder with partial RoPE. The released checkpoint has no MTP head. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Derived from Qwen3.8-27B. The Arete card does not disclose the inherited pretraining-token total. ([Arete 27B model card](https://huggingface.co/NousResearch/Arete-27B)) |
| Post-training methods | SFT Supervised fine-tuning with Inkling-generated supervision. The card explicitly excludes RL and preference optimization. ([Arete 27B model card](https://huggingface.co/NousResearch/Arete-27B)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://nousresearch.com/arete)
- [Model configuration](https://huggingface.co/NousResearch/Arete-27B/blob/main/config.json)
- [Technical report](https://nousresearch.com/arete)
- [Model license](https://huggingface.co/NousResearch/Arete-27B/blob/main/LICENSE)
- [Estimate memory for Nous Research Arete 27B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nous-research-arete-27b)

---
Source: [Nous Research Arete (27B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nous-research-arete-27b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
