# Gemma 3 (270M)

**Google** · Released 2025-08-14 · #26 of 152 (oldest → newest)

> Tiny Gemma 3 variant that preserves the family's local-global attention recipe at a toy scale.

[![Gemma 3 (270M) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-270m.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-270m.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 270M parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 262,144 (~262k) |
| License | Gemma Terms of Use + Gemma Prohibited Use Policy |
| Model release date | 2025-08-14 |
| Decoder type | Dense |
| Attention | Multi-query attention with QK-Norm and 5:1 sliding-window/global attention |
| Layer mix | 15 sliding-window + 3 global |
| KV cache / token (bf16) | 18 KiB · Very low |
| Key detail | Keeps the Gemma 3 stack shape while shrinking down to 4 attention heads, a single KV head, and the same 262k vocabulary. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens Pretraining budget for the 270M model. ([Gemma 3 270M model card](https://huggingface.co/google/gemma-3-270m)) |
| Post-training methods | Instruction tuning An IT checkpoint accompanies the pretrained model; its specific alignment stages are not disclosed. ([Gemma 3 270M release](https://developers.googleblog.com/en/introducing-gemma-3-270m/)) |
| AA Intelligence Index v4.3.2 | Total score 5.1 General N/A Scientific 1.8 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A74-mistral-small-31)
- [Model configuration](https://huggingface.co/google/gemma-3-270m/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2503.19786)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/12_gemma3)
- [Model license](https://ai.google.dev/gemma/prohibited_use_policy)
- [Estimate memory for Gemma 3 270M](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-3-270m)

---
Source: [Gemma 3 (270M) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
