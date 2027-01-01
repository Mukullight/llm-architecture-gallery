# MiniMax M2.7 (230B)

**MiniMax** · Released 2026-03-18 · #55 of 152 (oldest → newest)

> Agent-focused 230B follow-up built for self-evolution, agent harnesses, and productivity workflows.

[![MiniMax M2.7 (230B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-7-230b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/minimax-m2-7-230b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 230B total, 10B active (4.3% active) |
| Context (tokens) | 204,800 |
| License | MiniMax M2.7 Non-Commercial License |
| Model release date | 2026-03-18 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 62 GQA |
| KV cache / token (bf16) | 248 KiB · High |
| Key detail | The checkpoint retains M2.5's 62-layer sparse MoE backbone. MiniMax omitted the weights for the three MTP modules listed in the configuration. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 29.2T tokens (M2-series base) The shared base recipe uses 19.9T constant-phase and 9.3T decay/long-context tokens. Separate budgets for M2, M2.5, and M2.7 are not given. ([MiniMax M2 series technical report](https://arxiv.org/html/2605.26494v1)) |
| Post-training methods | SFT, RLVR Supervised fine-tuning and multi-domain RL, including executable verification for coding and agent tasks. Other domains also use learned rewards. ([MiniMax M2 series technical report](https://arxiv.org/html/2605.26494v1)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 8.8 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 22.8 General 34.7 Scientific 15.1 Coding 25.1 Agents 14.7 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M2.7/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.26494)
- [Model license](https://huggingface.co/MiniMaxAI/MiniMax-M2.7/blob/main/LICENSE)
- [Estimate memory for MiniMax M2.7 230B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=minimax-m2-7-230b)

---
Source: [MiniMax M2.7 (230B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-7-230b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
