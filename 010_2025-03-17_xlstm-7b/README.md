# xLSTM (7B)

**NXAI** · Released 2025-03-17 · #10 of 152 (oldest → newest)

> Recurrent 7B language model that replaces self-attention with xLSTM blocks built around matrix memory.

[![xLSTM (7B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xlstm-7b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/xlstm-7b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 7B parameters |
| Context (tokens) | No explicit limit |
| License | NXAI Community License Agreement |
| Model release date | 2025-03-17 |
| Decoder type | Recurrent |
| Attention | No self-attention; mLSTM recurrent layers with matrix memory |
| Layer mix | 32 mLSTM |
| KV cache / token (bf16) | 0 B · No cache |
| Key detail | Stateful recurrent architecture aimed at fast long-context inference without an explicit context window. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~2.3T tokens DCLM and selected high-quality data. ([Model card](https://huggingface.co/NX-AI/xLSTM-7b)) |
| Post-training methods | None (base model) The linked xLSTM-7b release is a pretrained completion model. ([Model card](https://huggingface.co/NX-AI/xLSTM-7b)) |

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/NX-AI/xLSTM-7b/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2503.13427)
- [Model license](https://huggingface.co/NX-AI/xLSTM-7b/blob/main/LICENSE)
- [Estimate memory for xLSTM 7B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xlstm-7b)

---
Source: [xLSTM (7B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xlstm-7b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
