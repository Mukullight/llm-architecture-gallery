# VibeThinker-3B (3B)

**Weibo** · Released 2026-06-15 · #83 of 152 (oldest → newest)

> Qwen2.5-Coder-based dense reasoner whose gains mainly come from verifier-driven post-training rather than a new block design.

[![VibeThinker-3B (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/vibethinker-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/vibethinker-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 151,936 (~152k) |
| License | MIT License |
| Model release date | 2026-06-15 |
| Decoder type | Dense |
| Attention | 8:1 GQA with RoPE |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 36 KiB · Low |
| Key detail | Standard Qwen2.5-Coder-style dense stack strengthened by curriculum SFT, MGPO RL, Long2Short RL, offline self-distillation, and Instruct RL. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 5.5T tokens (base-model coding training) Inherited Qwen2.5-Coder-3B budget; VibeThinker adds post-training rather than a new reported pretraining run. ([Technical report](https://arxiv.org/html/2606.16140v1), [Model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B)) |
| Post-training methods | SFT, RLVR, Distillation, RL Two-stage SFT, verifiable reasoning RL, offline self-distillation, then instruction RL with rubric rewards. ([Technical report](https://arxiv.org/html/2606.16140v1)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/WeiboAI/VibeThinker-3B/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.16140)
- [Model license](https://huggingface.co/WeiboAI/VibeThinker-3B#license)
- [Estimate memory for VibeThinker-3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=vibethinker-3b)

---
Source: [VibeThinker-3B (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/vibethinker-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
