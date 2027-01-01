# Llama 3 (8B)

**Meta** · Released 2024-04-18 · #2 of 152 (oldest → newest)

> Reference dense Llama stack used to contrast OLMo 2's normalization and attention choices.

[![Llama 3 (8B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-8b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-8b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters |
| Context (tokens) | 8,192 |
| License | Llama 3 Community License Agreement |
| Model release date | 2024-04-18 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 32 GQA |
| KV cache / token (bf16) | 128 KiB · Moderate |
| Key detail | Pre-norm baseline; wider than OLMo 2 at a similar scale. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >15T tokens Pretraining budget for the original April 2024 Llama 3 release. ([Model card](https://huggingface.co/meta-llama/Meta-Llama-3-8B)) |
| Post-training methods | SFT, DPO, RLHF The Instruct variant uses SFT, rejection sampling, PPO, and DPO with preference rankings. These stages apply to the instruct counterpart of the gallery's base configuration. ([Release post](https://ai.meta.com/blog/meta-llama-3/)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.5 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-olmo-2-summary)
- [Model configuration](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2407.21783)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama)
- [Model license](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/LICENSE)
- [Estimate memory for Llama 3 8B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=llama-3-8b)

---
Source: [Llama 3 (8B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-8b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
