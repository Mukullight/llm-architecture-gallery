# Nanbeige 4.1 (3B)

**BOSS Zhipin** · Released 2026-02-10 · #44 of 152 (oldest → newest)

> Small on-device oriented model that stays close to Llama 3.2 while nudging the scaling choices.

[![Nanbeige 4.1 (3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-1-3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-1-3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3B parameters |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-02-10 |
| Decoder type | Dense |
| Attention | GQA |
| Layer mix | 32 GQA |
| KV cache / token (bf16) | 64 KiB · Low |
| Key detail | Llama-like stack without tying input embeddings to the output layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 23T tokens (inherited base) Uses Nanbeige4-3B-Base, whose four pretraining phases total 23T tokens. The 4.1 release adds post-training. ([Nanbeige 4 base model card](https://huggingface.co/Nanbeige/Nanbeige4-3B-Base), [Nanbeige 4.1 technical report](https://arxiv.org/html/2602.13367v1)) |
| Post-training methods | SFT, RLHF, RLVR SFT, human-preference reward-model RL, pairwise RL, and reasoning/code RL with executable correctness checks. ([Nanbeige 4.1 technical report](https://arxiv.org/html/2602.13367v1)) |
| AA Intelligence Index v4.3.2 | Total score 8.4 General N/A Scientific 5.4 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A77-nanbeige-41-3b-a-strong-llama-3-successor)
- [Model configuration](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.13367)
- [Model license](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/blob/main/README.md)
- [Estimate memory for Nanbeige 4.1 3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nanbeige-4-1-3b)

---
Source: [Nanbeige 4.1 (3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-1-3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
