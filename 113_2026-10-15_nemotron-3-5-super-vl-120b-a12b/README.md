# Nemotron 3.5 Super VL (120B-A12B)

**NVIDIA** · Released 2026-10-15 · #113 of 152 (oldest → newest)

> NVIDIA's vision-language model extends the Nemotron 3 Super backbone with C-RADIO vision encoding and shared-weight multi-token prediction. The figure shows the language backbone, with the vision encoder and MTP omitted.

[![Nemotron 3.5 Super VL (120B-A12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-super-vl-120b-a12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-super-vl-120b-a12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 120B total, 12B active (10% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 131,072 |
| License | OpenMDW 1.1 |
| Model release date | 2026-10-15 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with eight GQA layers using NoPE |
| Layer mix | 8 GQA + 40 Mamba-2 + 40 LatentMoE; GQA + MoE MTP predictor |
| KV cache / token (bf16) | 8 KiB · Very low |
| Key detail | Routes each token to 22 of 512 experts in a 1,024-dimensional latent space, alongside one shared expert at the full 4,096-dimensional width. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1.2094T additional tokens Continued from Nemotron 3 Super Base with 1T distillation, 100B Indic, 35B context-extension, 65.4B agentic mid-training, and 9B context-recovery tokens. Separate 100B MTP-head warmup freezes the backbone. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR, RLHF, Distillation Vision-language SFT, verifiable-reward RL, human-feedback RL, and multi-teacher on-policy distillation. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| AA Intelligence Index v5.1 | Total score 12.5 Knowledge Work 20.5 Coding 3.7 Science 0.0 General 25.9 |
| AA Intelligence Index v5.0.2 | Total score 13.6 Knowledge Work 19.5 Coding 3.7 Science 5.4 General 25.9 |
| AA Intelligence Index v4.3.2 | Total score 26.5 General 32.6 Scientific 20.6 Coding 23.9 Agents 26.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Nemotron 3.5 Super VL 120B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-5-super-vl-120b-a12b)

---
Source: [Nemotron 3.5 Super VL (120B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-5-super-vl-120b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
