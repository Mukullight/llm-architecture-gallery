# Nanbeige 4.3 (33B)

**BOSS Zhipin** · Released 2026-10-24 · #120 of 152 (oldest → newest)

> Dense model for coding and tool-use agents, with a 52-layer Llama-style decoder and a 524,288-token context.

[![Nanbeige 4.3 (33B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-3-33b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-3-33b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 33B parameters |
| Context (tokens) | 524,288 |
| Vocabulary | 166,912 (~167k) |
| License | Apache License 2.0 |
| Model release date | 2026-10-24 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 52 GQA |
| KV cache / token (bf16) | 208 KiB · High |
| Key detail | Uses 52 distinct decoder layers with 56 query heads, 8 KV heads, and untied input and output embeddings. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model and base-model cards do not disclose the pretraining token count for Nanbeige4.3-33B-Base. ([Nanbeige 4.3 base model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-Base), [Nanbeige 4.3 model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)) |
| Post-training methods | Not disclosed The released chat model is derived from Nanbeige4.3-33B-Base, but its model card does not specify the post-training methods. ([Nanbeige 4.3 model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 18.1 Science N/A General 23.8 |
| AA Intelligence Index v5.0.2 | Total score 20.4 Knowledge Work 32.7 Coding 18.1 Science 6.8 General 23.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/config.json)
- [Model license](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/README.md)
- [Estimate memory for Nanbeige 4.3 33B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nanbeige-4-3-33b)

---
Source: [Nanbeige 4.3 (33B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-3-33b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
