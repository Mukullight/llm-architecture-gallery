# Naive-N0.5-Flash (309B)

**NaiveAI** · Released 2026-09-27 · #109 of 152 (oldest → newest)

> MiMo-V2.5-derived sparse MoE that replaces its global attention layers with GQA-based DeepSeek Sparse Attention for a native 1M-token context.

[![Naive-N0.5-Flash (309B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/naive-n0-5-flash-309b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/naive-n0-5-flash-309b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 309B total, 15.5B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 152,576 (~152k) |
| License | MIT License |
| Model release date | 2026-09-27 |
| Decoder type | Sparse MoE |
| Attention | GQA with sliding-window attention and DeepSeek Sparse Attention |
| Layer mix | 39 sliding-window + 9 GQA/DSA |
| KV cache / token (bf16) | 219.75 KiB · High |
| Key detail | Pairs a 128-token local window with top-2,048 DSA selection, four DSA KV heads, and a 16-head indexer. Uses 256 routed experts with top-8 routing and no full-attention layers. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 3T additional pretraining tokens Continued from MiMo-V2.5. The reported 3.25T adaptation budget also includes 50B frozen-backbone indexer-warmup tokens and 200B SFT tokens; inherited base training is separate. ([NaiveAI training procedure](https://naive.ai/en/research/)) |
| Post-training methods | SFT The final learning-rate decay stage uses supervised fine-tuning for 200B tokens. ([NaiveAI training procedure](https://naive.ai/en/research/)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/NaiveAI/Naive-N0.5-Flash/blob/main/config.json)
- [Technical report](https://naive.ai/en/research/)
- [Model license](https://huggingface.co/NaiveAI/Naive-N0.5-Flash/blob/main/LICENSE)
- [Estimate memory for Naive-N0.5-Flash 309B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=naive-n0-5-flash-309b)

---
Source: [Naive-N0.5-Flash (309B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/naive-n0-5-flash-309b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
