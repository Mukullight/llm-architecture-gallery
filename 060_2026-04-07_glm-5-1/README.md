# GLM-5.1 (744B)

**Z.ai** · Released 2026-04-07 · #60 of 152 (oldest → newest)

> Post-trained GLM refresh that keeps the GLM-5 backbone intact but targets stronger long-horizon agentic coding.

[![GLM-5.1 (744B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 744B total, 40B active (5.4% active) |
| Context (tokens) | 202,752 |
| License | MIT License |
| Model release date | 2026-04-07 |
| Decoder type | Sparse MoE |
| Attention | MLA with DeepSeek Sparse Attention |
| Layer mix | 78 MLA/DSA |
| KV cache / token (bf16) | 107.25 KiB · Moderate |
| Key detail | Architecture stays aligned with GLM-5, including its MTP-capable backbone; the main shift is post-training. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The official model card does not give a version-specific pretraining-token total. ([GLM-5.1 model card](https://huggingface.co/zai-org/GLM-5.1)) |
| Post-training methods | Not disclosed The official model card and documentation do not itemize version-specific training stages. ([GLM-5.1 documentation](https://docs.z.ai/guides/llm/glm-5.1)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 19.7 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 26.1 General 34.7 Scientific 17.3 Coding 23.4 Agents 25.3 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/zai-org/GLM-5.1/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.15763)
- [Model license](https://huggingface.co/zai-org/GLM-5.1/blob/main/README.md)
- [Estimate memory for GLM-5.1](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-5-1)

---
Source: [GLM-5.1 (744B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-1/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
