# Tencent Hy3-preview (295B-A21B)

**Tencent** · Released 2026-04-23 · #67 of 152 (oldest → newest)

> Tencent Hunyuan's 295B sparse MoE preview combines a dense first FFN layer, GQA with QK-Norm, and one extra MTP layer for faster generation.

[![Tencent Hy3-preview (295B-A21B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy3.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy3.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 295B total, 21B active (7.1% active) |
| Context (tokens) | 262,144 |
| License | Tencent Hy Community License Agreement |
| Model release date | 2026-04-23 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm |
| Layer mix | 80 GQA + 1 MTP layer |
| KV cache / token (bf16) | 320 KiB · Very high |
| Key detail | Uses 192 routed experts, 8 routed plus 1 shared expert active per token, sigmoid routing with expert bias, and a 3.8B MTP layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card and release post describe pretraining without a token count. ([Model card](https://huggingface.co/tencent/Hy3-preview), [Release post](https://www.tencent.com/tencent-unveils-hy3-preview-model-enhances-agent-capabilities-and-real-world-usability/)) |
| Post-training methods | RL Tencent reports reinforcement learning for coding and agentic tasks; the full alignment recipe and reward types are not specified. ([Model card](https://huggingface.co/tencent/Hy3-preview)) |
| AA Intelligence Index v4.3.2 | Total score 17.0 General N/A Scientific 3.6 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy3-preview/blob/main/config.json)
- [Technical report](https://www.tencent.com/en-us/articles/2202320.html)
- [Model license](https://huggingface.co/tencent/Hy3-preview/blob/main/LICENSE)
- [Estimate memory for Tencent Hy3-preview 295B-A21B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy3-preview-295b-a21b)

---
Source: [Tencent Hy3-preview (295B-A21B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy3-preview-295b-a21b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
