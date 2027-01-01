# Dory2.0 (4B)

**NVIDIA** · Released 2026-12-22 · #148 of 152 (oldest → newest)

> Dory2.0 has 52 layers, and you can run the middle 24 layers one to four times per request. With two passes, for example, a token goes through 14 + 24 + 24 + 14 = 76 layers.

[![Dory2.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-2-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaProduct (3 Householder updates per token) and full GQA (24 query heads, 8 KV heads) |
| Layer mix | 23 Gated DeltaProduct layers + 6 GQA layers + 23 ReLU² feed-forward layers |
| KV cache / token (bf16) | 36 KiB (two passes, separate caches) · Low |
| Key detail | Each pass adds back the output of the 14 input layers. Rank-256 adapters tell the model which pass it’s on and how many passes you requested. |
| Implementation note | With a separate KV cache for each pass, the six attention layers use 24, 36, 48, or 60 KiB per token in bf16 for one, two, three, or four passes. Keeping only the last pass’s keys and values reduces this to 24 KiB in all four cases. ([Dory 2.0 KV cache options](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#reducing-the-kv-cache-memory-overhead)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 7T tokens + 50B context-extension tokens NVIDIA trained Dory2.0 with one pass for the first 3.5T tokens and varied the number of passes for the next 3.5T. NVIDIA then used another 50B tokens to extend the context length from 8K to 256K. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/), [Dory 2.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)) |
| Post-training methods | SFT, RLVR, Distillation After supervised finetuning and 200 steps of GRPO with verifiable rewards, NVIDIA used Dory2.0 as its own teacher. For example, the model running four passes taught the model running three. ([Dory 2.0 training details](https://research.nvidia.com/labs/nemotron/dory2.0/)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2610.12582)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory2.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory2-0-4b)

---
Source: [Dory2.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory2-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
