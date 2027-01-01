# Mistral Large 3 (673B)

**Mistral AI** · Released 2025-12-02 · #36 of 152 (oldest → newest)

> Mistral's new flagship effectively adopts the DeepSeek architecture and retunes the expert sizes.

[![Mistral Large 3 (673B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-large-673-billion.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-large-673-billion.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 673B total, 41B active (6.1% active) |
| Context (tokens) | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2025-12-02 |
| Decoder type | Sparse MoE |
| Attention | MLA |
| Layer mix | 61 MLA |
| KV cache / token (bf16) | 68.625 KiB · Low |
| Key detail | Near-clone of DeepSeek V3 with larger experts, fewer routed experts, and multimodal support. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card describes training from scratch but does not report a training-token total. ([Mistral Large 3 model card](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)) |
| Post-training methods | Instruction tuning The released model is instruction-tuned; the card does not specify its supervised, preference, or RL training stages. ([Mistral Large 3 model card](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.5 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 9.3 General 17.1 Scientific 2.1 Coding 18.3 Agents 0.2 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A717-mistral-3)
- [Model configuration](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/main/params.json)
- [Model license](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/main/README.md)
- [Estimate memory for Mistral Large 3](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-large-3)

---
Source: [Mistral Large 3 (673B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-large-3/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
