# Llama 4 Maverick (400B)

**Meta** · Released 2025-04-05 · #12 of 152 (oldest → newest)

> Meta's large MoE follows the DeepSeek V3 playbook but with a more conventional attention stack.

[![Llama 4 Maverick (400B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-4-maverick-400b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/llama-4-maverick-400b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 400B total, 17B active (4.3% active) |
| Context (tokens) | 1,000,000 |
| License | Llama 4 Community License Agreement |
| Model release date | 2025-04-05 |
| Decoder type | Sparse MoE |
| Attention | GQA with RoPE in chunked layers and NoPE in full-attention layers |
| Layer mix | 36 chunked + 12 full GQA |
| KV cache / token (bf16) | 192 KiB · High |
| Key detail | Alternates dense and MoE blocks and uses fewer, larger experts than DeepSeek V3. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~22T tokens Pretraining-token count reported for Maverick, including its multimodal training data. ([Model card](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)) |
| Post-training methods | SFT, RL, DPO The Maverick Instruct recipe uses SFT, online RL, and a final lightweight DPO stage. ([Release post](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.2 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 9.3 General 18.8 Scientific 2.5 Coding 15.9 Agents 0.0 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A75-llama-4)
- [Model configuration](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json)
- [Technical report](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Model license](https://huggingface.co/meta-llama/Llama-4-Maverick)
- [Estimate memory for Llama 4 Maverick](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=llama-4-maverick)

---
Source: [Llama 4 Maverick (400B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/llama-4-maverick/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
