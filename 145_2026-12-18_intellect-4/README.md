# INTELLECT-4 (284B)

**Prime Intellect** · Released 2026-12-18 · #145 of 152 (oldest → newest)

> Prime Intellect post-trained DeepSeek-V4-Flash-Base as a recursive language model (RLM). In Prime Agent, it can write Python to call tools and delegate subtasks to other agents.

[![INTELLECT-4 (284B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/intellect-4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/intellect-4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 284B total, 13B active (4.6% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 129,280 |
| License | MIT License |
| Model release date | 2026-12-18 |
| Decoder type | Sparse MoE |
| Attention | MLA-style CSA/HCA with mHC |
| Layer mix | 2 SWA-only + 21 CSA + 20 HCA |
| KV cache / token (bf16) | 6.71875 KiB (growing global cache only) · Very low |
| Key detail | Each subagent has its own context and can start subagents of its own. The recursion happens between model calls. Each forward pass still goes through the 43 decoder layers once. |
| Implementation note | The config lists one multi-token prediction (MTP) layer, but the released checkpoint contains no MTP weights. ([INTELLECT-4 weight index](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/main/model.safetensors.index.json)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 32T tokens DeepSeek pretrained the underlying DeepSeek-V4-Flash-Base model on these tokens. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348v1), [INTELLECT-4 model card](https://huggingface.co/PrimeIntellect/INTELLECT-4)) |
| Post-training methods | SFT, RL Prime Intellect used 136B tokens for supervised finetuning, followed by asynchronous reinforcement learning on about 21,400 tasks with verifiable outcomes. ([INTELLECT-4 technical report](https://arxiv.org/html/2612.35428v1), [Prime Intellect release](https://www.primeintellect.ai/blog/intellect-4)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2612.35428)
- [Model license](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/main/LICENSE)
- [Estimate memory for INTELLECT-4](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=intellect-4)

---
Source: [INTELLECT-4 (284B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/intellect-4/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
