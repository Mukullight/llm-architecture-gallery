# Arcee AI Trinity Large (400B)

**Arcee AI** · Released 2026-01-27 · #40 of 152 (oldest → newest)

> Arcee's flagship blends several efficiency tricks into a DeepSeek-like coarse MoE design; the AA score shown here refers to the Trinity Large Thinking checkpoint.

[![Arcee AI Trinity Large (400B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/arcee-ai-trinity-large-400b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/arcee-ai-trinity-large-400b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 400B total, 13B active (3.3% active) |
| Context (tokens) | 512,000 |
| License | Apache License 2.0 |
| Model release date | 2026-01-27 |
| Decoder type | Sparse MoE |
| Attention | GQA with gated attention and 3:1 sliding-window/global attention |
| Layer mix | 45 sliding-window + 15 global |
| KV cache / token (bf16) | 240 KiB · High |
| Key detail | Combines QK-Norm, RoPE+NoPE, sandwich norm, and a coarse-grained MoE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 17T tokens Full Base checkpoint, including its mid-training anneals; the earlier TrueBase checkpoint used 10T. ([Trinity Large report](https://arxiv.org/html/2602.17004v1), [Trinity Large Thinking model card](https://huggingface.co/arcee-ai/Trinity-Large-Thinking)) |
| Post-training methods | SFT, RL Preview uses SFT; the later Thinking checkpoint adds instruction tuning and agentic RL. ([Trinity Large report](https://arxiv.org/html/2602.17004v1), [Trinity Large Thinking model card](https://huggingface.co/arcee-ai/Trinity-Large-Thinking)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.5 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 10.8 General 16.6 Scientific 8.4 Coding 20.6 Agents 0.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A720-arcee-ai-trinity-large)
- [Model configuration](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.17004)
- [Model license](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/main/README.md)
- [Estimate memory for Arcee AI Trinity Large 400B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=arcee-ai-trinity-large-400b)

---
Source: [Arcee AI Trinity Large (400B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/arcee-ai-trinity-large-400b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
