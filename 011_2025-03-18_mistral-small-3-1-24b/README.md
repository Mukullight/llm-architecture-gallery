# Mistral Small 3.1 (24B)

**Mistral AI** · Released 2025-03-18 · #11 of 152 (oldest → newest)

> Fast dense 24B model that drops the sliding-window setup used in older Mistral releases.

[![Mistral Small 3.1 (24B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-1-small-24b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-1-small-24b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 24B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-03-18 |
| Decoder type | Dense |
| Attention | GQA with 32 query heads and 8 KV heads |
| Layer mix | 40 GQA |
| KV cache / token (bf16) | 160 KiB · Moderate |
| Key detail | Latency-focused design with a smaller KV cache and fewer layers than Gemma 3 27B. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No pretraining-token total is given for this version. ([Mistral Small 3.1 Instruct model card](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)) |
| Post-training methods | Instruction tuning The released Instruct counterpart is instruction-tuned; the detailed supervised, preference, or RL recipe is not specified. ([Mistral Small 3.1 Instruct model card](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.4 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 7.1 General 12.8 Scientific 2.2 Coding 13.9 Agents 0.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A74-mistral-small-31)
- [Model configuration](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503/blob/main/config.json)
- [Technical report](https://mistral.ai/news/mistral-small-3-1)
- [Model license](https://mistral.ai/news/mistral-small-3-1)
- [Estimate memory for Mistral Small 3.1 24B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-small-3-1-24b)

---
Source: [Mistral Small 3.1 (24B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-small-3-1-24b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
