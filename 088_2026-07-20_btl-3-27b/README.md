# BTL-3 (27B)

**Bad Theory Labs** · Released 2026-07-20 · #88 of 152 (oldest → newest)

> Agent-oriented Qwen3.6-27B derivative that adds a rank-32 LoRA adapter for coding, structured tool use, and long multi-turn execution.

[![BTL-3 (27B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/btl-3-27b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/btl-3-27b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 27B base + 934 MB LoRA adapter |
| Context (tokens) | 262,144 |
| Vocabulary | 248,320 (~248k) |
| License | Apache License 2.0 |
| Model release date | 2026-07-20 |
| Decoder type | Dense hybrid |
| Attention | 3:1 Gated DeltaNet and gated attention with GQA |
| Layer mix | 16 gated attention + 48 DeltaNet |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Retains Qwen3.6-27B's 64-layer hybrid stack while adapting its attention, DeltaNet, and FFN projections through rank-32 LoRA. The MTP head ships with the Qwen base model. BTL-3 distributes only the adapter. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Qwen3.6-27B derivative; its model card does not disclose a pretraining token count. ([BTL-3 model card](https://huggingface.co/badtheorylabs/BTL-3)) |
| Post-training methods | RL, LoRA Released as the RL-0013 rank-32 LoRA adapter. The card does not specify the reward source or a separate SFT stage. ([BTL-3 model card](https://huggingface.co/badtheorylabs/BTL-3)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/badtheorylabs/BTL-3/blob/main/adapter_config.json)
- [Model license](https://huggingface.co/badtheorylabs/BTL-3/blob/main/LICENSE)
- [Estimate memory for BTL-3 27B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=btl-3-27b)

---
Source: [BTL-3 (27B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/btl-3-27b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
