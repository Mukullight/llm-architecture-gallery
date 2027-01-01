# Kolibri-1 (78B)

**Aleph Alpha** · Released 2026-10-03 · #110 of 152 (oldest → newest)

> Aleph Alpha's German-English reasoning model uses 50 MoE blocks with a 4:1 mix of sliding-window and global GQA.

[![Kolibri-1 (78B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kolibri-1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kolibri-1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 78B total, 3.46B active (4.4% active) |
| Context (tokens) | 262,144 native; 1,048,576 extrapolated |
| Vocabulary | 128,000 |
| License | Apache License 2.0 |
| Model release date | 2026-10-03 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and 4:1 sliding-window/global attention |
| Layer mix | 40 sliding-window + 10 global GQA |
| KV cache / token (bf16) | 100 KiB · Moderate |
| Key detail | Uses top-6 routing over 384 experts plus one shared expert, with sandwich RMSNorm, RoPE in local layers, and NoPE in global layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~24T tokens Includes 20T pretraining, 3.4T midtraining, and 200B context-extension tokens; the report rounds the combined budget to 24T. ([Technical report](https://aleph-alpha.com/downloads/tech-report.pdf)) |
| Post-training methods | SFT, RLVR, Distillation SFT is followed by RL with verifiable rewards across 38 environments, with targeted on-policy self-distillation for low-reward groups. ([Technical report](https://aleph-alpha.com/downloads/tech-report.pdf)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Aleph-Alpha/Kolibri-1/blob/main/config.json)
- [Technical report](https://aleph-alpha.com/downloads/tech-report.pdf)
- [Model license](https://huggingface.co/Aleph-Alpha/Kolibri-1/blob/main/README.md)
- [Estimate memory for Kolibri-1 78B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kolibri-1-78b)

---
Source: [Kolibri-1 (78B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kolibri-1-78b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
