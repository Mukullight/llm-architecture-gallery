# GLM-4.7 (355B)

**Z.ai** · Released 2025-12-22 · #39 of 152 (oldest → newest)

> Immediate GLM predecessor that stays closer to the older GLM-4.5 style before the MLA shift.

[![GLM-4.7 (355B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-7-355b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-4-7-355b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 355B total, 32B active (9% active) |
| Context (tokens) | 202,752 |
| License | MIT License |
| Model release date | 2025-12-22 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 92 GQA |
| KV cache / token (bf16) | 368 KiB · Very high |
| Key detail | Serves as the pre-MLA, pre-sparse-attention baseline and uses an MTP-3-style setup. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 23T tokens (inherited GLM-4.5 base) The team confirms GLM-4.5, 4.6, and 4.7 share a base model; 23T is its pretraining and mid-training budget. ([GLM-4.5 report](https://arxiv.org/html/2508.06471), [GLM team AMA](https://www.reddit.com/r/LocalLLaMA/comments/1ptxm3x/comment/nvks5ju/)) |
| Post-training methods | SFT, RL Reprocessed SFT data followed by RL using the slime framework; the full reward recipe is not specified. ([GLM team AMA](https://www.reddit.com/r/LocalLLaMA/comments/1ptxm3x/comment/nvkcvrp/)) |
| AA Intelligence Index v4.3.2 | Total score 17.4 General N/A Scientific 3.2 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A721-glm-5)
- [Model configuration](https://huggingface.co/zai-org/GLM-4.7/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2508.06471)
- [Model license](https://huggingface.co/zai-org/GLM-4.7/blob/main/README.md)
- [Estimate memory for GLM-4.7 355B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-4-7-355b)

---
Source: [GLM-4.7 (355B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-4-7-355b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
