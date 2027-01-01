# Amazon Ergo (1.1T-A55B)

**Amazon** · Released 2026-12-01 · #136 of 152 (oldest → newest)

> Amazon Ergo pairs three 512-token sliding-window attention layers with one global layer. The first of its 64 decoder blocks uses a dense feed-forward network. Each of the other 63 activates eight routed experts and one shared expert per token.

[![Amazon Ergo (1.1T-A55B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.1T total, 55B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Amazon Ergo Open-Weights License |
| Model release date | 2026-12-01 |
| Decoder type | Sparse MoE |
| Attention | GQA with 64 query heads, 8 KV heads, and Q/K RMSNorm. Local layers use RoPE and global layers use NoPE. |
| Layer mix | 48 sliding-window GQA + 16 global GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | The sigmoid router reads all 8,192 input dimensions and selects 8 of 256 routed experts. Each expert applies ReLU² and RMSNorm. The model adds the shared expert’s output to the weighted sum of routed outputs. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Amazon reports more than 10T tokens of text training data, including source code, technical documentation, web text, and synthetic text. The pretraining-only token count is undisclosed. ([Amazon public summary of training content, sections 1.3 and 2.5](https://huggingface.co/Amazon-FMR/Ergo/blob/main/Amazon_Ergo_Public_Summary_of_Training_Content.pdf)) |
| Post-training methods | Not disclosed Amazon confirms safety post-training for the released checkpoint. It has not disclosed the training algorithms. ([Amazon Ergo model card, safety and privacy](https://huggingface.co/Amazon-FMR/Ergo#safety-and-privacy), [Amazon Ergo release announcement](https://www.aboutamazon.com/amazon-ergo)) |
| AA Intelligence Index v5.1 | Total score 34.8 Knowledge Work 52.8 Coding 36.8 Science 12.3 General 37.3 |
| AA Intelligence Index v5.0.2 | Total score 38.0 Knowledge Work 51.0 Coding 36.8 Science 26.9 General 37.3 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json)
- [Technical report](https://www.aboutamazon.com/amazon-ergo)
- [Model license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)
- [Estimate memory for Amazon Ergo 1.1T-A55B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=amazon-ergo-1-1t-a55b)

---
Source: [Amazon Ergo (1.1T-A55B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/amazon-ergo-1-1t-a55b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
