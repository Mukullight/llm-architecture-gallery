# Kimi K2.5 (1T)

**Moonshot AI** · Released 2026-01-27 · #41 of 152 (oldest → newest)

> Native-multimodal Moonshot flagship that keeps the K2/DeepSeek-style MoE layout and pushes native context to 256k.

[![Kimi K2.5 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-5.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/kimi-k2-5.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 32B active (3.2% active) |
| Context (tokens) | 262,144 |
| License | Modified MIT License |
| Model release date | 2026-01-27 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Keeps the 384-expert K2 backbone, but adds multimodal capabilities (not shown) and doubles the native context length. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~15T additional tokens Continued pretraining from Kimi K2 on a mixed visual and text corpus; this excludes K2's earlier pretraining. ([Technical report](https://arxiv.org/html/2602.02276v1)) |
| Post-training methods | SFT, RLVR SFT and RL combine verifiable outcome rewards with generative reward models. Parallel-agent RL trains the orchestrator to delegate work. ([Technical report](https://arxiv.org/html/2602.02276v1)) |
| AA Intelligence Index v4.3.2 | Total score 19.4 General N/A Scientific 6.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A72-moonshot-ais-kimi-k25-a-deepseek-like-model-at-a-1-trillion-parameter-scale)
- [Model configuration](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2602.02276)
- [Model license](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/LICENSE)
- [Estimate memory for Kimi K2.5](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=kimi-k2-5)

---
Source: [Kimi K2.5 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/kimi-k2-5/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
