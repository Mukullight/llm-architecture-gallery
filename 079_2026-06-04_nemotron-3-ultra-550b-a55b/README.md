# Nemotron 3 Ultra (550B-A55B)

**NVIDIA** · Released 2026-06-04 · #79 of 152 (oldest → newest)

> NVIDIA's Ultra model scales the Nemotron 3 hybrid stack to 550B total parameters while keeping 55B active per token.

[![Nemotron 3 Ultra (550B-A55B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-ultra-550b-a55b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-ultra-550b-a55b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 550B total, 55B active (10% active) |
| Context (tokens) | 1,000,000 |
| License | NVIDIA Nemotron Open Model License |
| Model release date | 2026-06-04 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with a few GQA layers using NoPE |
| Layer mix | 12 GQA + 48 Mamba-2 + 48 MoE |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | Scales the latent-MoE hybrid to 108 layers with 48 Mamba-2, 48 latent MoE, and 12 GQA layers. Its MTP module pairs attention with an MoE block. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 20T + 33B long-context tokens The main pretraining run uses 20T tokens, followed by 33B tokens of long-context continued pretraining. ([Nemotron 3 Ultra technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR, RLHF, Distillation SFT and multi-environment RLVR train the student. Specialized teachers, including RLHF-trained chat and alignment teachers, are consolidated through multi-teacher on-policy distillation. ([Nemotron 3 Ultra technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work 14.8 Coding 0.9 Science N/A General 27.4 |
| AA Intelligence Index v5.0.2 | Total score 11.8 Knowledge Work 13.0 Coding 0.9 Science 6.0 General 27.4 |
| AA Intelligence Index v4.3.2 | Total score 22.9 General 34.1 Scientific 15.8 Coding 20.4 Agents 18.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)
- [Model license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Estimate memory for Nemotron 3 Ultra 550B-A55B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-ultra-550b-a55b)

---
Source: [Nemotron 3 Ultra (550B-A55B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-ultra-550b-a55b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
