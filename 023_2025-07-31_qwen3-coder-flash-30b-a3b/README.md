# Qwen3 Coder Flash (30B-A3B)

**Alibaba Cloud** · Released 2025-07-31 · #23 of 152 (oldest → newest)

> Coding-tuned Qwen model that keeps a straightforward grouped-query MoE stack instead of the newer hybrid-attention variants.

[![Qwen3 Coder Flash (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-coder-flash-30b-a3b-mixture-of-experts.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen3-coder-flash-30b-a3b-mixture-of-experts.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3.3B active (11% active) |
| Context (tokens) | 262,144 native (1,048,576 with YaRN) |
| License | Apache License 2.0 |
| Model release date | 2025-07-31 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 48 GQA |
| KV cache / token (bf16) | 96 KiB · Moderate |
| Key detail | Uses 128 experts with 8 active per token and a native 256k context window for coding workloads. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The 30B card omits a token count. The 7.5T figure in the initial Coder release describes the 480B model. ([Model card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct), [Coder release](https://qwenlm.github.io/blog/qwen3-coder/)) |
| Post-training methods | Not disclosed The 30B card confirms post-training but does not give a separate method breakdown. ([Model card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)) |
| AA Intelligence Index v4.3.2 | Total score 9.6 General N/A Scientific 1.9 Coding N/A Agents N/A |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A74-qwen3-coder-next-an-attention-hybrid-for-coding)
- [Model configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
- [Model license](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/LICENSE)
- [Estimate memory for Qwen3 Coder Flash 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen3-coder-flash-30b-a3b)

---
Source: [Qwen3 Coder Flash (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-coder-flash-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
