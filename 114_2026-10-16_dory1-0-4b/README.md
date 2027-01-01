# Dory1.0 (4B)

**NVIDIA** · Released 2026-10-16 · #114 of 152 (oldest → newest)

> NVIDIA's dense looped transformer applies a shared 20-block core twice between 8-block input and output stacks, using normalized GPT (nGPT) residual updates.

[![Dory1.0 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-1-0-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dory-1-0-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 131,072 (~131k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-10-16 |
| Decoder type | Dense |
| Attention | Gated GQA; 3:1 sliding-window/full, RoPE |
| Layer mix | 8 input + 20 shared × 2 passes + 8 output (56 applications) |
| KV cache / token (bf16) | 224 KiB · High |
| Key detail | Reinjects the input-stack output before each recurrent pass. The 36 distinct blocks give 56 block applications by default, with L2-normalized residual updates and a 1,024-token attention window. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens + 300B context-extension tokens The model card reports pretraining and context extension separately. ([Dory 1.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)) |
| Post-training methods | SFT, RL, Distillation SFT uses teacher-generated data, followed by multi-environment GRPO for reasoning, coding, tool use, and instruction following. ([Dory 1.0 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)) |

## Related concepts

[Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/main/config.json)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Dory1.0 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dory1-0-4b)

---
Source: [Dory1.0 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dory1-0-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
