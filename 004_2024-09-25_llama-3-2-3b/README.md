# Llama 3.2 (3B)

**Meta** · Released 2024-09-25 · #4 of 152 (oldest → newest)

> Small Llama baseline used to show how closely Nanbeige follows the mainstream compact decoder recipe.

[![Llama 3.2 (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-2-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-3-2-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3B parameters |
| Context (tokens) | 131,072 |
| License | Llama 3.2 Community License Agreement |
| Model release date | 2024-09-25 |
| Decoder type | Dense |
| Attention | GQA |
| Layer mix | 28 GQA |
| KV cache / token (bf16) | 112 KiB · Moderate |
| Key detail | Reference small-model Llama architecture with tied embeddings. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Up to 9T tokens Pretraining-only figure reported for the 1B and 3B models. Pruning and teacher-logit distillation are part of their pretraining. ([Model card](https://huggingface.co/meta-llama/Llama-3.2-3B)) |
| Post-training methods | SFT, DPO The Instruct variant uses repeated SFT, rejection sampling, and DPO. These alignment stages apply to the instruct counterpart of the gallery's base configuration. ([Model card](https://huggingface.co/meta-llama/Llama-3.2-3B)) |
| AA Intelligence Index v4.3.2 | Total score 5.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A77-nanbeige-41-3b-a-strong-llama-3-successor)
- [Model license](https://huggingface.co/meta-llama/Llama-3.2-3B/blob/main/LICENSE.txt)
- [Estimate memory for Llama 3.2 3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=llama-3-2-3b)

---
Source: [Llama 3.2 (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/llama-3-2-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
