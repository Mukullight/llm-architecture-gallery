# MiniMax M2 (230B)

**MiniMax** · Released 2025-10-23 · #29 of 152 (oldest → newest)

> MiniMax's flagship returns to full attention and looks like a leaner, sparser cousin of Qwen3.

[![MiniMax M2 (230B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-230b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-230b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 230B total, 10B active (4.3% active) |
| Context (tokens) | 196,608 |
| Vocabulary | 200,064 |
| License | Modified MIT License |
| Model release date | 2025-10-23 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm and partial RoPE |
| Layer mix | 62 GQA |
| KV cache / token (bf16) | 248 KiB · High |
| Key detail | Applies RMSNorm across all 6,144 query and 1,024 key dimensions before splitting them into heads. Each token activates 8 of 256 routed experts. MiniMax trained three MTP modules during continued pretraining and omitted their weights from the public checkpoint. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 29.2T tokens (M2-series base) The series report gives 19.9T tokens in the constant phase and 9.3T in decay and context extension. It does not separate pretraining budgets by M2-series checkpoint. ([Technical report](https://arxiv.org/html/2605.26494v1)) |
| Post-training methods | SFT, RLVR The M2-series recipe uses SFT and mixed-domain RL with executable task rewards, plus process and completion-time rewards. The recipe evolves across M2, M2.5, and M2.7. ([Technical report](https://arxiv.org/html/2605.26494v1)) |
| AA Intelligence Index v4.3.2 | Total score 18.6 General N/A Scientific 7.3 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A7131-per-layer-qk-norm)
- [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.26494)
- [Model license](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/README.md)
- [Estimate memory for MiniMax M2 230B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m2-230b)

---
Source: [MiniMax M2 (230B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-230b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
