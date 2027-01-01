# InfiX-V1 (209B-A14B)

**InfiX** · Released 2026-12-01 · #138 of 152 (oldest → newest)

> InfiX-V1 has 42 decoder blocks. The first uses a dense feed-forward network. In each of the remaining 41, a token passes through one shared expert and 13 of 288 routed experts.

[![InfiX-V1 (209B-A14B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/infix-v1.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/infix-v1.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 209B total, 14B active (6.7% active) |
| Context (tokens) | 262,144 in the released config (up to 1M reported) |
| Vocabulary | 129,280 |
| License | MIT |
| Model release date | 2026-12-01 |
| Decoder type | Sparse MoE |
| Attention | Grouped-query attention with Q/K RMSNorm, partial RoPE, and a learned attention sink per query head |
| Layer mix | 30 sliding-window GQA + 12 full GQA |
| KV cache / token (bf16) | 174 KiB · High |
| Key detail | The sliding-window layers use eight KV heads with 192-dimensional keys. The full-attention layers use four KV heads with 128-dimensional keys. Both use 128-dimensional values. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 13.36T tokens The team expanded the model four times during pretraining on 8K-token sequences, then extended the context length in three stages. ([InfiX-V1 technical report, section 5](https://arxiv.org/html/2611.41324#S5)) |
| Post-training methods | None (base model) The released checkpoint is the pretrained base model. The report also evaluates a separately post-trained model called InfiX-V1-preview. ([InfiX-V1 base model card](https://huggingface.co/InfiX-ai/InfiX-V1-base)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2611.41324)
- [Model license](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/main/LICENSE)
- [Estimate memory for InfiX-V1 209B-A14B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=infix-v1-209b-a14b)

---
Source: [InfiX-V1 (209B-A14B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/infix-v1-209b-a14b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
