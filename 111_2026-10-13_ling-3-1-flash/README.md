# Ling 3.1 Flash (560B)

**InclusionAI** · Released 2026-10-13 · #111 of 152 (oldest → newest)

> Hybrid MoE that extends Ling 3.0 Flash to 72 layers, with seven Kimi Delta Attention layers for every gated MLA layer.

[![Ling 3.1 Flash (560B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-1-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-1-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 560B total, 25B active (4.5% active) |
| Context (tokens) | 1M reported; 262,144 in config |
| Vocabulary | 157,184 (~157k) |
| License | MIT License |
| Model release date | 2026-10-13 |
| Decoder type | Sparse hybrid |
| Attention | 7:1 Kimi Delta Attention and gated MLA |
| Layer mix | 63 Kimi Delta Attention + 9 gated MLA + 1 MTP layer |
| KV cache / token (bf16) | 10.125 KiB · Very low |
| Key detail | Uses four initial dense FFN layers, top-8 routing over 512 experts plus one shared expert, and MLA with a 1,536-dimensional query bottleneck and 512-dimensional KV latent. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >10T tokens (training corpus) The official disclosure gives a lower bound on the preprocessed text corpus for Ling 3.1 Flash. It does not give tokens seen during pretraining. ([Training data summary](https://huggingface.co/inclusionAI/AI-Transparency/resolve/main/Ling-3.1_TDS-Summary.pdf)) |
| Post-training methods | RL The release post confirms reinforcement learning improved task performance while increasing reasoning length and interaction rounds. It does not specify the reward types or full recipe. ([Release post](https://developer.ant-ling.com/zh-CN/blogs/ling-3.1-flash)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 41.1 Coding N/A Science N/A General N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-3.1-flash/blob/main/config.json)
- [Technical report](https://huggingface.co/inclusionAI/Ling-3.1-flash)
- [Model license](https://huggingface.co/inclusionAI/Ling-3.1-flash/blob/main/README.md)
- [Estimate memory for Ling 3.1 Flash](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-3-1-flash)

---
Source: [Ling 3.1 Flash (560B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-3-1-flash/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
