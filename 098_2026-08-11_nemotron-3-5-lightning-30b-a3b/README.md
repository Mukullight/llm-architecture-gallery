# Nemotron 3.5 Lightning (30B-A3B)

**NVIDIA** · Released 2026-08-11 · #98 of 152 (oldest → newest)

> NVIDIA's 30B hybrid model keeps 3B parameters active and extends the Nemotron 3 Nano backbone with a 1M-token context window and multi-token prediction.

[![Nemotron 3.5 Lightning (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-lightning-30b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nemotron-3-5-lightning-30b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 131,072 |
| License | OpenMDW 1.1 |
| Model release date | 2026-08-11 |
| Decoder type | Hybrid MoE |
| Attention | Mostly Mamba-2 with six GQA layers using NoPE |
| Layer mix | 6 GQA + 23 Mamba-2 + 23 MoE; GQA + MoE MTP predictor |
| KV cache / token (bf16) | 6 KiB · Very low |
| Key detail | Adds a shared GQA-plus-MoE MTP predictor to the 52-layer Nemotron 3 Nano backbone. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 1.021T additional tokens Continued from Nemotron 3 Nano Base with 1T distillation tokens and 21B long-context tokens. A separate 100B-token MTP-head warmup freezes the backbone. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| Post-training methods | SFT, RLVR Single-stage text-only supervised fine-tuning followed by reinforcement learning with verifiable rewards. ([Nemotron 3.5 technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 0.2 Science N/A General 20.6 |
| AA Intelligence Index v5.0.2 | Total score 5.5 Knowledge Work 1.2 Coding 0.2 Science 0.6 General 20.6 |
| AA Intelligence Index v4.3.2 | Total score 12.9 General 26.3 Scientific 5.3 Coding 16.3 Agents 2.6 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $L$ (decoder layers) | 52 |
| $n_{kv}$ (KV heads) | 2 |
| Experts per MoE layer | 6 of 128 routed + 1 shared |
| Context | 1M |
| KV cache per token | 3,072 values over all layers (6 KiB in bf16) |

From the architecture diagram:

- Mamba-2 and MoE are separate layers, with a few GQA layers: 5 x (Mamba-MoE-Mamba-MoE-Mamba-Attn-MoE), 3 x (Mamba-MoE), 1 x (Mamba-Attn-MoE), 4 x (Mamba-MoE) = 52 layers
- GQA with 2 KV heads and NoPE (no positional encoding at all)
- Mamba-2 mixer: Linear, Conv1D, SSM state update, SiLU gate, RMSNorm, Linear
- MoE: 6 of 128 routed experts plus 1 shared expert

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Nemotron 3.5 Lightning (30B-A3B) interleaves softmax attention with linear-time mixers: *Mostly Mamba-2 with six GQA layers using NoPE*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $n_h$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: NoPE

The attention layers add no positional signal. Order comes only from the causal mask $M$.

#### Token mixer: Mamba-2 (selective SSM)

Mamba-2 is a selective state-space layer. A data-dependent scalar decay $a_t$ updates a matrix state. It runs as a scan in $O(T)$ time with a constant-size cache:

$$
a_t = \exp(-\Delta_t\, e^{A}),\qquad H_t = a_t\, H_{t-1} + \Delta_t\, x_t B_t^{\top},\qquad y_t = H_t\, C_t + D \odot x_t
$$

$$
\mathrm{out}_t = \big(y_t \odot \mathrm{SiLU}(z_t)\big)\, W^{\text{out}},\qquad (x_t, z_t, B_t, C_t, \Delta_t) = \text{projections of } \mathrm{Conv1D}(\bar h)_t
$$

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

### 4b. Mixture of experts

Each MoE layer holds $128$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $6$. A shared expert always runs.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

In this stack the token mixers and the FFN/MoE layers are separate layers, not paired inside one block. Each layer $F$ (attention, Mamba or FFN/MoE) has its own pre-norm residual update:

$$
h^{(\ell)} = h^{(\ell-1)} + F_\ell\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad F_\ell \in \{\mathrm{Attn},\, \mathrm{Mamba},\, \mathrm{FFN/MoE}\}
$$

### 6. Layer stack

Layer mix: **6 GQA + 23 Mamba-2 + 23 MoE; GQA + MoE MTP predictor**.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 3,072 cached values over all layers, 6 KiB in bf16.

Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/main/config.json)
- [Technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)
- [Model license](https://openmdw.ai/license/1-1/)
- [Estimate memory for Nemotron 3.5 Lightning 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nemotron-3-5-lightning-30b-a3b)

---
Source: [Nemotron 3.5 Lightning (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-3-5-lightning-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
