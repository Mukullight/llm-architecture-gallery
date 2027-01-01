# Llama 3.2 (1B)

**Meta** · Released 2024-09-25 · #3 of 152 (oldest → newest)

> Small dense Llama baseline in the Qwen comparison, with fewer layers but more width.

[![Llama 3.2 (1B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-2-1b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-2-1b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1B parameters |
| Context (tokens) | 131,072 |
| License | Llama Community License Agreement (variant-specific) |
| Model release date | 2024-09-25 |
| Decoder type | Dense |
| Attention | GQA |
| Layer mix | 16 GQA |
| KV cache / token (bf16) | 32 KiB · Low |
| Key detail | Wider architecture with more heads than Qwen3 0.6B. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Up to 9T tokens Pretraining-only figure reported for the 1B and 3B models. Pruning and teacher-logit distillation are part of their pretraining. ([Model card](https://huggingface.co/meta-llama/Llama-3.2-1B)) |
| Post-training methods | SFT, DPO The Instruct variant uses repeated SFT, rejection sampling, and DPO. These alignment stages apply to the instruct counterpart of the gallery's base configuration. ([Model card](https://huggingface.co/meta-llama/Llama-3.2-1B)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.7 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A761-qwen3-dense)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama)
- [Model license](https://huggingface.co/meta-llama/Llama-3.2-1B/blob/main/LICENSE.txt)
- [Estimate memory for Llama 3.2 1B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=llama-3-2-1b)

---
Source: [Llama 3.2 (1B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-2-1b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
