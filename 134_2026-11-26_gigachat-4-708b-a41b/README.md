# GigaChat 4 (708B-A41B)

**Sber** · Released 2026-11-26 · #134 of 152 (oldest → newest)

> GigaChat 4 uses Gated DeltaNet in three of every four decoder layers. The fourth uses gated multi-head latent attention with a sparse indexer that selects up to 2,048 earlier tokens per query.

[![GigaChat 4 (708B-A41B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gigachat-4-708b-a41b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gigachat-4-708b-a41b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 708B total, 41B active (5.8% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 128,256 |
| License | MIT License |
| Model release date | 2026-11-26 |
| Decoder type | Sparse hybrid |
| Attention | Gated DeltaNet and gated MLA with DeepSeek Sparse Attention |
| Layer mix | 48 Gated DeltaNet + 16 gated MLA/DSA, plus 1 recurrent MTP layer |
| KV cache / token (bf16) | 22 KiB · Very low |
| Key detail | The first three feed-forward layers are dense. Each of the remaining 61 layers activates 8 of 256 routed experts and one shared expert per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 15.35T-token corpus, 20T-token pretraining target Sber sampled web text, code, and other sources at different rates. The same high-quality documents could appear more than once. ([GigaChat 4 technical report, section 2.1](https://giga.chat/blog/en/posts/gigachat-4-tech-report)) |
| Post-training methods | SFT, RL, Distillation After supervised fine-tuning, Sber trained specialist models with reinforcement learning. A single student learned from those specialists through on-policy distillation. ([Model card, training and alignment](https://huggingface.co/ai-sage/GigaChat4-708B-A41B#training-and-alignment)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/ai-sage/GigaChat4-708B-A41B/blob/main/config.json)
- [Technical report](https://giga.chat/blog/en/posts/gigachat-4-tech-report)
- [Model license](https://huggingface.co/ai-sage/GigaChat4-708B-A41B/blob/main/LICENSE.txt)
- [Estimate memory for GigaChat 4 708B-A41B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gigachat-4-708b-a41b)

---
Source: [GigaChat 4 (708B-A41B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gigachat-4-708b-a41b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
