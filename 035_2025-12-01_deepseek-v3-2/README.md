# DeepSeek V3.2 (671B)

**DeepSeek** · Released 2025-12-01 · #35 of 152 (oldest → newest)

> DeepSeek's successor keeps the V3 template but adds sparse attention to cut long-context costs.

[![DeepSeek V3.2 (671B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-2-671b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-2-671b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 671B total, 37B active (5.5% active) |
| Context (tokens) | 128,000 |
| License | MIT License |
| Model release date | 2025-12-01 |
| Decoder type | Sparse MoE |
| Attention | MLA with DeepSeek Sparse Attention |
| Layer mix | 61 MLA/DSA |
| KV cache / token (bf16) | 83.875 KiB · Moderate |
| Key detail | Adds sparse attention while retaining the DeepSeek V3-style MTP path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 943.7B continued-training tokens + 2.1B indexer warm-up Additional DSA training from V3.1-Terminus. The report does not give a cumulative pretraining total. ([DeepSeek V3.2 report](https://arxiv.org/html/2512.02556v1)) |
| Post-training methods | SFT, RLVR, RL, Distillation Specialist distillation and mixed GRPO; rule-based reasoning/agent rewards and rubric-based generative rewards. Tool-use cold start uses SFT. ([DeepSeek V3.2 report](https://arxiv.org/html/2512.02556v1)) |
| AA Intelligence Index v4.3.2 | Total score 16.0 General N/A Scientific 6.0 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A716-deepseek-v32)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2512.02556)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/LICENSE)
- [Estimate memory for DeepSeek V3.2](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v3-2)

---
Source: [DeepSeek V3.2 (671B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v3-2/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
