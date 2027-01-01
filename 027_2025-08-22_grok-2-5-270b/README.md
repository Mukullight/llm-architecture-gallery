# Grok 2.5 (270B)

**xAI** · Released 2025-08-22 · #27 of 152 (oldest → newest)

> Grok 2.5 runs one shared feed-forward network and two of its eight routed experts for each token. Its estimated 115B active parameters include the input embedding and output matrices.

[![Grok 2.5 (270B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/grok-2-5-270b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/grok-2-5-270b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 270B total, 115B active (42.6% active) |
| Context (tokens) | 131,072 |
| License | Grok 2 Community License Agreement |
| Model release date | 2025-08-22 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 64 GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | Both the shared feed-forward network and the routed experts use gated GELU (GEGLU). Each block adds the shared output to the weighted expert output and divides the sum by √2. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The released Grok 2 checkpoint does not publish its training-data size. ([Grok 2 model card](https://huggingface.co/xai-org/grok-2)) |
| Post-training methods | Not disclosed The release is post-trained, but its model card does not specify SFT, DPO, or reward methods. ([Grok 2 model card](https://huggingface.co/xai-org/grok-2)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A710-grok-25)
- [Model configuration](https://huggingface.co/xai-org/grok-2/blob/main/config.json)
- [Model license](https://huggingface.co/xai-org/grok-2/blob/main/README.md)
- [Estimate memory for Grok 2.5 270B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=grok-2-5-270b)

---
Source: [Grok 2.5 (270B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/grok-2-5-270b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
