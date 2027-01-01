# Nemotron 3 Super (120B-A12B)

**NVIDIA** · Released 2026-03-11 · #52 of 152 (oldest → newest)

> The Super variant scales up Nano and adds both latent experts and native speculative decoding support.

[![Nemotron 3 Super (120B-A12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-super-120b-a12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-super-120b-a12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 120B total, 12B active (10% active) |
| Context (tokens) | 1,000,000 |
| License | NVIDIA Nemotron Open Model License |
| Model release date | 2026-03-11 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with a few GQA layers using NoPE |
| Layer mix | 8 GQA + 40 Mamba-2 + 40 MoE |
| KV cache / token (bf16) | 8 KiB · Very low |
| Key detail | Adds latent-space MoE and shared-weight MTP for fast inference. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 25T + 51B long-context tokens The main pretraining run uses 25T tokens. Two context-extension phases add 34B and 17B tokens. ([Nemotron 3 Super technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR, RLHF Supervised fine-tuning, multi-environment and software-engineering RL with verifiable rewards, then human-feedback alignment. ([Nemotron 3 Super technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 1.3 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 12.8 General 22.1 Scientific 12.0 Coding 18.1 Agents 0.6 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A7182-nemotron-3-super)
- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)
- [Model license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Estimate memory for Nemotron 3 Super 120B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-super-120b-a12b)

---
Source: [Nemotron 3 Super (120B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-super-120b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
