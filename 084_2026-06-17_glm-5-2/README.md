# GLM-5.2 (744B)

**Z.ai** · Released 2026-06-17 · #84 of 152 (oldest → newest)

> Long-context GLM refresh that keeps the 744B sparse MoE backbone and adds IndexShare for 1M-token DSA inference.

[![GLM-5.2 (744B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5.2.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5.2.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 744B total, 40B active (5.4% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2026-06-17 |
| Decoder type | Sparse MoE |
| Attention | MLA with DeepSeek Sparse Attention and IndexShare |
| Layer mix | 78 MLA/DSA |
| KV cache / token (bf16) | 93 KiB · Moderate |
| Key detail | Reuses each full DSA indexer result across the next three layers, making 1M-token sparse attention cheaper. The checkpoint includes one MTP layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not publish a pretraining-token total for this version. ([GLM-5.2 model card](https://huggingface.co/zai-org/GLM-5.2)) |
| Post-training methods | RL, Distillation Agentic RL includes PPO-based CompactionRL. Parallel on-policy distillation merges more than ten expert models. ([CompactionRL report](https://arxiv.org/html/2607.05378), [GLM-5.2 release](https://z.ai/blog/glm-5.2)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding N/A Science N/A General 30.3 |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 29.5 Coding N/A Science N/A General 30.3 |
| AA Intelligence Index v4.3.2 | Total score 33.7 General 36.9 Scientific 31.0 Coding 26.1 Agents 37.5 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.15763)
- [Model license](https://huggingface.co/zai-org/GLM-5.2/blob/main/README.md)
- [Estimate memory for GLM-5.2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-5-2)

---
Source: [GLM-5.2 (744B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
