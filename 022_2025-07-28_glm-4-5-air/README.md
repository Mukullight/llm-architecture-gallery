# GLM-4.5-Air (106B)

**Z.ai** · Released 2025-07-28 · #22 of 152 (oldest → newest)

> Compact GLM-4.5 companion that keeps the same agent-oriented sparse MoE recipe at a smaller serving footprint.

[![GLM-4.5-Air (106B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-5-air.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-5-air.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 106B total, 12B active (11.3% active) |
| Context (tokens) | 131,072 |
| License | MIT License |
| Model release date | 2025-07-28 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 46 GQA |
| KV cache / token (bf16) | 184 KiB · High |
| Key detail | Shrinks the GLM-4.5 layout to 46 layers, keeps the dense warmup, and inherits the MTP training recipe. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The report gives 23T tokens for GLM-4.5 but does not separately establish Air's budget. ([GLM-4.5 report](https://arxiv.org/html/2508.06471)) |
| Post-training methods | SFT, RLVR, RLHF, RLAIF, Distillation The series recipe combines SFT, expert RL with rule-based, human, and AI feedback, and expert distillation. ([GLM-4.5 report](https://arxiv.org/html/2508.06471)) |
| AA Intelligence Index v4.3.2 | Total score 11.1 General N/A Scientific 3.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/zai-org/GLM-4.5-Air/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2508.06471)
- [Model license](https://huggingface.co/zai-org/GLM-4.5-Air/blob/main/README.md)
- [Estimate memory for GLM-4.5-Air](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-4-5-air)

---
Source: [GLM-4.5-Air (106B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-5-air/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
