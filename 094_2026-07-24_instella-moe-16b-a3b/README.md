# Instella-MoE (16B-A3B)

**AMD** · Released 2026-07-24 · #94 of 152 (oldest → newest)

> Instella-MoE adds a sigmoid output gate to DeepSeek-style multi-head latent attention. After one dense layer, each of its 26 MoE layers uses two shared experts and six of 64 routed experts per token.

[![Instella-MoE (16B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/instella-moe-16b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/instella-moe-16b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 16B total, 2.8B active (17.5% active) |
| Context (tokens) | 65,536 |
| Vocabulary | 128,896 |
| License | Research-Only RAIL Model License |
| Model release date | 2026-07-24 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with partial RoPE |
| Layer mix | 27 gated MLA (1 dense FFN + 26 MoE) |
| KV cache / token (bf16) | 28.6875 KiB (compact MLA cache) · Low |
| Key detail | FarSkip-Collective feeds the full block input directly to the experts. The next layer can start attention once the attention and shared-expert outputs have been added to the residual, while the routed outputs are still being combined. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 7.1T tokens AMD trained one MTP head during pretraining on 4,096-token sequences and mid-training on about 100B tokens of STEM and reasoning data. AMD disabled the head for the YaRN context extension. The 65,536-token Base checkpoint omits its weights. ([Instella-MoE technical report](https://arxiv.org/html/2609.00791v1#S2.SS2), [AMD release announcement](https://rocm.blogs.amd.com/artificial-intelligence/instella-moe/README.html)) |
| Post-training methods | SFT, DPO, RLVR, Distillation AMD fine-tuned the Base model with SFT and DPO, then trained it with verifiable instruction-following rewards and on-policy distillation from multiple teachers. The final Think checkpoint config lists 32,768 positions. ([Instella-MoE technical report](https://arxiv.org/html/2609.00791v1#S2.SS9), [Think checkpoint configuration](https://huggingface.co/amd/Instella-MoE-16B-A3B-Think/blob/main/config.json)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://arxiv.org/html/2609.00791v1#S2.F2)
- [Model configuration](https://huggingface.co/amd/Instella-MoE-16B-A3B-Base/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2609.00791)
- [Model license](https://huggingface.co/amd/Instella-MoE-16B-A3B-Base/blob/main/LICENSE)
- [Estimate memory for Instella-MoE 16B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=instella-moe-16b-a3b)

---
Source: [Instella-MoE (16B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/instella-moe-16b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
