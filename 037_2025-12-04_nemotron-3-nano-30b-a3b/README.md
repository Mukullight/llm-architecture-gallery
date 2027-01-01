# Nemotron 3 Nano (30B-A3B)

**NVIDIA** · Released 2025-12-04 · #37 of 152 (oldest → newest)

> NVIDIA's Nano model is the most extreme transformer-state-space hybrid in the gallery.

[![Nemotron 3 Nano (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 1,000,000 |
| License | NVIDIA Nemotron Open Model License |
| Model release date | 2025-12-04 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with a few GQA layers using NoPE |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | Interleaves Mamba-2 and MoE blocks, using attention only sparingly. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 25T + 121B long-context tokens The main pretraining run uses 25T tokens, followed by 121B tokens of long-context continued pretraining. ([Nemotron 3 Nano technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR, RLHF Supervised fine-tuning, multi-environment reinforcement learning with verifiable rewards, and human-feedback alignment. ([Nemotron 3 Nano technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)) |
| AA Intelligence Index v4.3.2 | Total score 6.8 General N/A Scientific 2.3 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A7181-nemotron-3-nano)
- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)
- [Model license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Estimate memory for Nemotron 3 Nano 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-nano-30b-a3b)

---
Source: [Nemotron 3 Nano (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-nano-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
