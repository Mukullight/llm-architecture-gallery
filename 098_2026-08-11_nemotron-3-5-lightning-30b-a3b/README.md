# Nemotron 3.5 Lightning (30B-A3B)

**NVIDIA** · Released 2026-08-11 · #98 of 152 (oldest → newest)

> NVIDIA's 30B hybrid model keeps 3B parameters active and extends the Nemotron 3 Nano backbone with a 1M-token context window and multi-token prediction.

[![Nemotron 3.5 Lightning (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-lightning-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-lightning-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 131,072 |
| License | OpenMDW 1.1 |
| Model release date | 2026-08-11 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with six GQA layers using NoPE |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE; GQA + MoE MTP predictor |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | Adds a shared GQA-plus-MoE MTP predictor to the 52-layer Nemotron 3 Nano backbone. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1.021T additional tokens Continued from Nemotron 3 Nano Base with 1T distillation tokens and 21B long-context tokens. A separate 100B-token MTP-head warmup freezes the backbone. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR Single-stage text-only supervised fine-tuning followed by reinforcement learning with verifiable rewards. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.2 Science N/A General 20.6 |
| AA Intelligence Index v5.0.2 | Total score 5.5 Knowledge Work 1.2 Coding 0.2 Science 0.6 General 20.6 |
| AA Intelligence Index v4.3.2 | Total score 12.9 General 26.3 Scientific 5.3 Coding 16.3 Agents 2.6 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Nemotron 3.5 Lightning 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-5-lightning-30b-a3b)

---
Source: [Nemotron 3.5 Lightning (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-5-lightning-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
