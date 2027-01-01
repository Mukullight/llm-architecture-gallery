# GLM-5 (744B)

**Z.ai** · Released 2026-02-11 · #45 of 152 (oldest → newest)

> Huge GLM refresh that adopts both MLA and DeepSeek Sparse Attention for flagship-scale inference.

[![GLM-5 (744B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-744b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-744b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 744B total, 40B active (5.4% active) |
| Context (tokens) | 202,752 |
| License | MIT License |
| Model release date | 2026-02-11 |
| Decoder type | Sparse MoE |
| Attention | MLA with DeepSeek Sparse Attention |
| Layer mix | 78 MLA/DSA |
| KV cache / token (bf16) | 107.25 KiB · Moderate |
| Key detail | Bigger than GLM-4.7, with more experts, fewer layers, and DeepSeek-style MTP. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28.5T tokens Combined pretraining and mid-training budget for the base model. ([GLM-5 report](https://arxiv.org/html/2602.15763)) |
| Post-training methods | SFT, RLVR, RL, Distillation SFT, reasoning/agentic/general RL, and on-policy cross-stage distillation. General RL combines rule-based and model-based rewards. ([GLM-5 report](https://arxiv.org/html/2602.15763)) |
| AA Intelligence Index v4.3.2 | Total score 21.8 General N/A Scientific 3.8 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A721-glm-5)
- [Model configuration](https://huggingface.co/zai-org/GLM-5/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.15763)
- [Model license](https://huggingface.co/zai-org/GLM-5/blob/main/README.md)
- [Estimate memory for GLM-5 744B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-5-744b)

---
Source: [GLM-5 (744B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-744b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
