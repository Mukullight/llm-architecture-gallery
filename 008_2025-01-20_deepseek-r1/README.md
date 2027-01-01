# DeepSeek R1 (671B)

**DeepSeek** · Released 2025-01-20 · #8 of 152 (oldest → newest)

> Reasoning-tuned DeepSeek model built on the V3 architecture rather than a new base design.

[![DeepSeek R1 (671B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-r1-671b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-r1-671b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 671B total, 37B active (5.5% active) |
| Context (tokens) | 128,000 |
| License | MIT License |
| Model release date | 2025-01-20 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Architecture matches DeepSeek V3, including the MTP-1 path; the main change is the reasoning-oriented training recipe. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 14.8T tokens (inherited base) R1 starts from DeepSeek V3 Base; this is the base pretraining count, excluding R1 post-training. ([DeepSeek V3 report](https://arxiv.org/html/2412.19437v2), [DeepSeek R1 report](https://arxiv.org/html/2501.12948v1)) |
| Post-training methods | SFT, RLVR, RLHF Cold-start SFT, reasoning GRPO, rejection-sampling SFT, then RL with verifiable rewards and human-preference reward models. ([DeepSeek R1 report](https://arxiv.org/html/2501.12948v1)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.5 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 11.4 General 22.2 Scientific 4.5 Coding 19.2 Agents 0.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A78-kimi-k2-and-kimi-k2-thinking)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2501.12948)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/LICENSE)
- [Estimate memory for DeepSeek R1](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-r1)

---
Source: [DeepSeek R1 (671B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-r1/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
