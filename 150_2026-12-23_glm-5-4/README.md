# GLM-5.4 (744B)

**Z.ai** · Released 2026-12-23 · #150 of 152 (oldest → newest)

> GLM-5.4 runs decoder layers 27–54 twice. The 26 layers before the loop and the 24 after it run once, giving 106 layer applications per token from 78 distinct layers.

[![GLM-5.4 (744B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-4.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/glm-5-4.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 744B total, 40B active (5.4% active), 754B with the MTP layer |
| Context (tokens) | 1,048,576 |
| Vocabulary | 154,880 (~155k) |
| License | GLM-5.4 License |
| Model release date | 2026-12-23 |
| Decoder type | Sparse MoE |
| Attention | Multi-head latent attention (MLA) with DeepSeek Sparse Attention, IndexShare, and a 128-token sliding window on the second pass |
| Layer mix | 26 layers run once, 28 run twice, and 24 run once. The first 3 use dense FFNs and the other 75 use MoE. The 24-layer vision encoder and 1 MTP layer are separate from the decoder. |
| KV cache / token (bf16) | 93 KiB (growing prefix only) · Moderate |
| Key detail | On the second pass, each middle layer reuses its weights and the token positions selected on the first pass. Each pass has its own residual gate. The router can pick a different set of 8 out of 256 experts on each pass. One shared expert processes every token. |
| Implementation note | Z.ai lists both GLM-5.2 and GLM-5.4 as 744B-A40B. Why does GLM-5.4 require more computation per token? The 28 layers in the loop run twice, even though we count their weights only once. ([Z.ai's GLM-5 model sizes](https://github.com/zai-org/GLM-5#download-model)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Z.ai converted the pretrained GLM-5 base to a looped decoder through continued training. It did not report the additional token count. ([GLM-5.4 release](https://z.ai/blog/glm-5.4)) |
| Post-training methods | Not disclosed Z.ai describes how it trained the loop but does not specify the post-training recipe for the released weights. ([GLM-5.4 release](https://z.ai/blog/glm-5.4), [GLM-5.4 model card](https://huggingface.co/zai-org/GLM-5.4)) |
| AA Intelligence Index v5.1 | Total score 37.2 Knowledge Work 54.6 Coding 35.5 Science 15.7 General 42.8 |
| AA Intelligence Index v5.0.2 | Total score 41.7 Knowledge Work 52.7 Coding 35.5 Science 35.7 General 42.8 |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Looped Transformer](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Residuals](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json)
- [Technical report](https://z.ai/blog/glm-5.4)
- [Model license](https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE)
- [Estimate memory for GLM-5.4](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=glm-5-4)

---
Source: [GLM-5.4 (744B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
