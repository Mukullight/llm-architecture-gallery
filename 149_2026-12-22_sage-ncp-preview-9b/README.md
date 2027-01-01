# Sage-NCP-Preview (9B)

**Shanghai AI Laboratory** · Released 2026-12-22 · #149 of 152 (oldest → newest)

> InternLM's Sage-NCP-Preview-9B is a text-only LLM. In addition to the next token, it predicts a vector representing the next four tokens. The authors call this second task Next Concept Prediction (NCP).

[![Sage-NCP-Preview (9B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sage-ncp-preview-9b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/sage-ncp-preview-9b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8.9B total |
| Context (tokens) | 262,144 (Instruct, Agent, and Blender), 8,192 (Base) |
| Vocabulary | 248,320 |
| License | Apache License 2.0 |
| Model release date | 2026-12-22 |
| Decoder type | Dense hybrid |
| Attention | Three Gated DeltaNet layers followed by one multi-head latent attention (MLA) layer |
| Layer mix | 24 Gated DeltaNet + 8 MLA across an 8-layer token encoder, a 16-layer concept predictor, and an 8-layer token decoder |
| KV cache / token (bf16) | 5.625 KiB (compact MLA cache, averaged over four tokens) · Very low |
| Key detail | The encoder averages the hidden states of tokens 1–4 into one vector. The predictor uses it to estimate the vector for tokens 5–8. This prediction guides the decoder as it generates tokens 5–8 one at a time. |
| Implementation note | The predictor processes only 1,024 positions for a 4,096-token input. The encoder and decoder still process all 4,096 positions. The diagram omits the learned residual connections within and across the three stages. ([Sage-NCP model implementation](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/modeling_sage_ncp.py#L1696)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 20T tokens InternLM pretrained Sage on English and Chinese text, code, scientific documents, and patents. After pretraining, the team increased the share of code, math, and science questions and averaged three mid-training checkpoints to obtain Base. ([Sage Base model overview](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base#model-overview), [Training and checkpoints](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base#training-and-checkpoints)) |
| Post-training methods | SFT For Instruct, the team merged four supervised fine-tuning checkpoints trained from Base-Agentic. Two runs focused on math and instruction following, and two covered general tasks. ([Sage Instruct model card](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct#model-overview)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/config.json)
- [Model license](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base/blob/main/LICENSE)
- [Estimate memory for Sage-NCP-Preview 9B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=sage-ncp-preview-9b)

---
Source: [Sage-NCP-Preview (9B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/sage-ncp-preview-9b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
