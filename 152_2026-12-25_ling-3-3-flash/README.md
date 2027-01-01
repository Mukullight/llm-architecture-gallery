# Ling 3.3 Flash (560B)

**InclusionAI** · Released 2026-12-25 · #152 of 152 (oldest → newest)

> Ling-3.3-flash accepts text, images, and video. The figure shows the text decoder, where every eighth layer uses compressed sparse attention (CSA).

[![Ling 3.3 Flash (560B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-3-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-3-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 560B total, 25B active (4.5% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 157,184 (~157k) |
| License | MIT License |
| Model release date | 2026-12-25 |
| Decoder type | Sparse hybrid |
| Attention | 7:1 Kimi Delta Attention and compressed sparse attention (gated MLA) |
| Layer mix | 63 Kimi Delta Attention (KDA) + 9 compressed sparse attention (CSA) |
| KV cache / token (bf16) | 10.6875 KiB (MLA latents, rotary keys, and pooled indexer keys) · Very low |
| Key detail | What gets compressed here? The indexer uses one key per four tokens to select up to 512 blocks. MLA still attends to the individual tokens in the selected blocks, plus the tokens seen so far in the current block. |
| Implementation note | The first 4 layers use dense feedforward networks. In each of the remaining 68 layers, the router selects 8 of 512 experts per token. One additional shared expert processes every token. ([Ling 3.3 Flash decoder](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/modeling_bailing_moe_v3_3.py#L1559)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >10T text tokens (training corpus) InclusionAI reports the size of the text corpus after preprocessing. The number of tokens seen during pretraining is undisclosed. ([Training data summary, section 1.3](https://huggingface.co/inclusionAI/AI-Transparency/resolve/main/Ling-3.3-flash_TDS-Summary.pdf)) |
| Post-training methods | Not disclosed InclusionAI used Ling 3.0 models to generate examples for tasks such as coding and instruction following. The authors don’t specify which post-training methods they used for Ling 3.3 Flash. ([Training data summary, section 2.5](https://huggingface.co/inclusionAI/AI-Transparency/resolve/main/Ling-3.3-flash_TDS-Summary.pdf), [Model card](https://huggingface.co/inclusionAI/Ling-3.3-flash)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/config.json)
- [Model license](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/README.md)
- [Estimate memory for Ling 3.3 Flash](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-3-3-flash)

---
Source: [Ling 3.3 Flash (560B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-3-3-flash/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
