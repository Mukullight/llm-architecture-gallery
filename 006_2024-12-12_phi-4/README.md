# Phi-4 (14B)

**Microsoft** · Released 2024-12-12 · #6 of 152 (oldest → newest)

> Microsoft's 14B dense Phi refresh stays close to Phi-3-medium but swaps its sliding-window attention for full-context GQA and a larger tokenizer.

[![Phi-4 (14B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/phi-4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/phi-4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 14B parameters |
| Context (tokens) | 16,384 |
| License | MIT License |
| Model release date | 2024-12-12 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 40 GQA |
| KV cache / token (bf16) | 200 KiB · High |
| Key detail | Classic pre-norm RMSNorm stack with GQA, 40 heads, 10 KV heads, and a 100,352-token vocabulary. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 9.8T tokens The model card reports 9.8T training tokens. ([Phi-4 model card](https://huggingface.co/microsoft/phi-4)) |
| Post-training methods | SFT, DPO Supervised fine-tuning followed by pivotal-token and judge-guided DPO stages. ([Phi-4 technical report](https://arxiv.org/html/2412.08905v1)) |
| AA Intelligence Index v4.3.2 | Total score 5.9 General N/A Scientific 1.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/microsoft/phi-4/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2412.08905)
- [Model license](https://huggingface.co/microsoft/phi-4/blob/main/LICENSE)
- [Estimate memory for Phi-4](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=phi-4)

---
Source: [Phi-4 (14B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/phi-4/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
