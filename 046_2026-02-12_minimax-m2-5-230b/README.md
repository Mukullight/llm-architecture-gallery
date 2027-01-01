# MiniMax-M2.5 (230B)

**MiniMax** · Released 2026-02-12 · #46 of 152 (oldest → newest)

> Popular 230B coder that opts for a classic architecture instead of the newer hybrid-attention ideas.

[![MiniMax-M2.5 (230B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-5-230b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-5-230b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 230B total, 10B active (4.3% active) |
| Context (tokens) | 196,608 |
| License | Modified MIT License |
| Model release date | 2026-02-12 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 62 GQA |
| KV cache / token (bf16) | 248 KiB · High |
| Key detail | The full-attention backbone uses 10B active parameters per token. The configuration lists three MTP modules, and the released checkpoint omits their weights. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 29.2T tokens (M2-series base) The series report gives 19.9T tokens in the constant phase and 9.3T in decay and context extension. It does not separate pretraining budgets by M2-series checkpoint. ([Technical report](https://arxiv.org/html/2605.26494v1)) |
| Post-training methods | SFT, RLVR The M2-series recipe uses SFT and mixed-domain RL with executable task rewards, plus process and completion-time rewards. The recipe evolves across M2, M2.5, and M2.7. ([Technical report](https://arxiv.org/html/2605.26494v1)) |
| AA Intelligence Index v4.3.2 | Total score 22.8 General N/A Scientific 10.8 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A76-minimax-m25-a-strong-coder-with-only-230b-parameters)
- [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.26494)
- [Model license](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/main/README.md)
- [Estimate memory for MiniMax M2.5 230B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m2-5-230b)

---
Source: [MiniMax-M2.5 (230B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-5-230b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
