# Nemotron Cascade 3 (30B-A3B)

**NVIDIA** · Released 2026-12-18 · #147 of 152 (oldest → newest)

> NVIDIA post-trained Nemotron 3 Nano Base for agentic coding. Cascade 3 keeps the same 52 layers. Only 6 use attention, each with 32 query heads and 2 KV heads.

[![Nemotron Cascade 3 (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-cascade-3-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-cascade-3-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 1,048,576 in config |
| Vocabulary | 131,072 |
| License | OpenMDW 1.1 |
| Model release date | 2026-12-18 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with a few GQA layers using NoPE |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | In each MoE layer, the router selects 6 of 128 experts per token. A shared expert processes every token and has twice the intermediate width of a routed expert (3,712 vs. 1,856). Both use squared ReLU. |
| Implementation note | The 30B-A3B name rounds both parameter counts. The checkpoint contains 31.58B parameters. For this architecture, NVIDIA reports 3.2B active parameters per token, or 3.6B including embeddings. ([Nemotron 3 Nano architecture, section 2.1](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf#page=3)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 25T + 121B long-context tokens NVIDIA pretrained Nemotron 3 Nano Base on 25T tokens and then used another 121B tokens to extend the context window. Cascade 2 and Cascade 3 both start from this checkpoint. ([Nemotron 3 Nano technical report, sections 2.3 and 2.5](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf), [Cascade 3 model card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#introduction)) |
| Post-training methods | Cascade RL, Distillation NVIDIA combined Cascade RL with multi-domain on-policy distillation (MOPD). The team built nearly 1 million environments and tasks for agentic coding, including software engineering and terminal use. ([NVIDIA's Cascade 3 release notes](https://research.nvidia.com/labs/nemotron/nemotron-cascade-3/)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

## Further reading and tools

- [Architecture source](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#model-architecture)
- [Model configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/config.json)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Nemotron Cascade 3 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-cascade-3-30b-a3b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html#measured-ram-and-speed)

---
Source: [Nemotron Cascade 3 (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-cascade-3-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
