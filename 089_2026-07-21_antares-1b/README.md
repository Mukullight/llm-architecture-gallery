# Antares (1B)

**Cisco** · Released 2026-07-21 · #89 of 152 (oldest → newest)

> Cisco Foundation AI's compact terminal agent uses a dense Granite 4.0 backbone and is post-trained with SFT and GRPO for vulnerability localization.

[![Antares (1B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/antares-1b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/antares-1b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 100,352 |
| License | Apache License 2.0 |
| Model release date | 2026-07-21 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 40 GQA |
| KV cache / token (bf16) | 80 KiB · Moderate |
| Key detail | Retains Granite 4.0's MuP scaling multipliers and tied input/output embeddings, then adds SFT and GRPO for terminal-based vulnerability localization. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Initialized from Granite 4.0 1B; the Antares report does not give an inherited pretraining-token total. ([Antares report](https://cisco-foundation-ai.github.io/antares/technical-report.pdf)) |
| Post-training methods | SFT, RLVR, Distillation Teacher-generated SFT trajectories, followed by GRPO with vulnerability-localization rewards against ground truth. ([Antares report](https://cisco-foundation-ai.github.io/antares/technical-report.pdf)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/fdtn-ai/antares-1b/blob/main/config.json)
- [Technical report](https://cisco-foundation-ai.github.io/antares/technical-report.pdf)
- [Model license](https://huggingface.co/fdtn-ai/antares-1b/blob/main/README.md)
- [Estimate memory for Antares 1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=antares-1b)

---
Source: [Antares (1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/antares-1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
