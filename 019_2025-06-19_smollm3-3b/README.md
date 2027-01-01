# SmolLM3 (3B)

**Hugging Face** · Released 2025-06-19 · #19 of 152 (oldest → newest)

> Compact dense model that experiments with leaving out positional encodings in selected layers.

[![SmolLM3 (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/smollm3-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/smollm3-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3B parameters |
| Context (tokens) | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-06-19 |
| Decoder type | Dense |
| Attention | GQA with periodic NoPE layers |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 72 KiB · Low |
| Key detail | Every fourth layer omits RoPE to test a NoPE-style cadence. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 11.2T tokens Reported pretraining total; reasoning mid-training adds 140B tokens separately. ([Model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base)) |
| Post-training methods | SFT, APO For SmolLM3-3B Instruct, SFT is followed by Anchored Preference Optimization and checkpoint merging. The linked Base checkpoint precedes these stages. ([Training recipe](https://huggingface.co/blog/smollm3)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A77-smollm3)
- [Model configuration](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/smollm3)
- [Model license](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/blob/main/README.md)
- [Estimate memory for SmolLM3 3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=smollm3-3b)

---
Source: [SmolLM3 (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/smollm3-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
