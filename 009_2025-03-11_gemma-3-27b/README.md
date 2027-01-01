# Gemma 3 (27B)

**Google** · Released 2025-03-11 · #9 of 152 (oldest → newest)

> Gemma's flagship text stack leans on local attention more aggressively than Gemma 2.

[![Gemma 3 (27B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-27b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-27b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 27B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 262,144 (~262k) |
| License | Gemma Terms of Use + Gemma Prohibited Use Policy |
| Model release date | 2025-03-11 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm and 5:1 sliding-window/global attention |
| Layer mix | 52 sliding-window + 10 global |
| KV cache / token (bf16) | 496 KiB · Very high |
| Key detail | Built around a 27B sweet spot with heavier local attention and a large 262k multilingual vocabulary. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 14T tokens Includes text and image data; pretraining uses knowledge distillation. ([Gemma 3 report](https://arxiv.org/html/2503.19786)) |
| Post-training methods | Distillation, RLHF, RLVR IT checkpoint uses teacher distillation and RL with human-feedback reward models, code execution, and math ground truth. ([Gemma 3 report](https://arxiv.org/html/2503.19786)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.1 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 4.9 General 6.9 Scientific 2.2 Coding 11.6 Agents 0.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A74-mistral-small-31)
- [Model configuration](https://huggingface.co/google/gemma-3-27b-it/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2503.19786)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/12_gemma3)
- [Model license](https://ai.google.dev/gemma/prohibited_use_policy)
- [Estimate memory for Gemma 3 27B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-3-27b)

---
Source: [Gemma 3 (27B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-27b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
