# DeepSeek V3 (671B)

**DeepSeek** · Released 2024-12-26 · #7 of 152 (oldest → newest)

> DeepSeek's flagship template kicked off the recent wave of large open MoE models.

[![DeepSeek V3 (671B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-671b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v3-671b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 671B total, 37B active (5.5% active) |
| Context (tokens) | 128,000 |
| License | DeepSeek License Agreement v1.0 |
| Model release date | 2024-12-26 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Uses a dense prefix, shared expert, and MTP-1 objective to keep a very large model practical. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 14.8T tokens Base pretraining budget, before post-training. ([DeepSeek V3 report](https://arxiv.org/html/2412.19437v2)) |
| Post-training methods | SFT, RLVR, RL, Distillation SFT includes R1-generated reasoning data. GRPO combines rule-based math/code rewards with learned reward models. ([DeepSeek V3 report](https://arxiv.org/html/2412.19437v2)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.3 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 8.5 General 15.3 Scientific 1.5 Coding 17.9 Agents 0.1 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A75-llama-4)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2412.19437)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V3/blame/main/LICENSE-MODEL)
- [Estimate memory for DeepSeek V3](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v3)

---
Source: [DeepSeek V3 (671B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v3/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
