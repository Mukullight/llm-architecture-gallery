# GLM-4.5 (355B)

**Z.ai** · Released 2025-07-28 · #21 of 152 (oldest → newest)

> Agent-oriented instruction/reasoning hybrid that borrows DeepSeek's dense-prefix MoE layout.

[![GLM-4.5 (355B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-5-355b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-5-355b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 355B total, 32B active (9% active) |
| Context (tokens) | 131,072 |
| License | MIT License |
| Model release date | 2025-07-28 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 92 GQA |
| KV cache / token (bf16) | 368 KiB · Very high |
| Key detail | Starts with three dense layers before MoE routing, keeps a shared expert, and uses MTP during training. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 23T tokens Combined pretraining and mid-training budget. ([GLM-4.5 report](https://arxiv.org/html/2508.06471)) |
| Post-training methods | SFT, RLVR, RLHF, RLAIF, Distillation SFT and expert RL cover reasoning, agents, and chat; expert capabilities are distilled into the final model. ([GLM-4.5 report](https://arxiv.org/html/2508.06471)) |
| AA Intelligence Index v4.3.2 | Total score 12.8 General N/A Scientific 6.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A711-glm-45)
- [Model configuration](https://huggingface.co/zai-org/GLM-4.5/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2508.06471)
- [Model license](https://huggingface.co/zai-org/GLM-4.5/blob/main/README.md)
- [Estimate memory for GLM-4.5 355B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-4-5-355b)

---
Source: [GLM-4.5 (355B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-5-355b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
