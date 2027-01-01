# Nemotron 3 Nano (4B)

**NVIDIA** · Released 2026-03-16 · #54 of 152 (oldest → newest)

> Compact on-device hybrid that compresses Nemotron Nano 9B v2 into a mostly Mamba-2 stack with only four attention layers.

[![Nemotron 3 Nano (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-nano-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| License | NVIDIA Nemotron Open Model License |
| Model release date | 2026-03-16 |
| Decoder type | Dense hybrid |
| Attention | GQA with NoPE in 4 attention layers |
| Layer mix | 4 GQA + 21 Mamba-2 + 17 FFN |
| KV cache / token (bf16) | 16 KiB · Very low |
| Key detail | Its 17 feed-forward blocks apply an up-projection, squared ReLU, and a down-projection. The separate Mamba-2 blocks have their own gate. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 213B recovery-distillation tokens Compressed from Nano 9B v2, descended from a 20T-token pretrained 12B model. The 4B recovery stages use 63B and 150B tokens; this is additional recovery training, not a from-scratch pretraining total. ([NVIDIA Nano 4B training details](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b), [NVIDIA Nemotron Nano 2 technical report](https://research.nvidia.com/labs/adlr/files/NVIDIA-Nemotron-Nano-2-Technical-Report.pdf)) |
| Post-training methods | Distillation, SFT, RLVR Compression recovery distillation, two SFT stages, and three RLVR stages for instruction following and tool use. ([NVIDIA Nano 4B training details](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.0 Science N/A General 7.1 |
| AA Intelligence Index v5.0.2 | Total score 1.8 Knowledge Work 0.2 Coding 0.0 Science 0.0 General 7.1 |
| AA Intelligence Index v4.3.2 | Total score 4.8 General 8.8 Scientific 2.4 Coding 8.0 Agents 0.1 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b)
- [Model license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Estimate memory for Nemotron 3 Nano 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-nano-4b)

---
Source: [Nemotron 3 Nano (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-nano-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
