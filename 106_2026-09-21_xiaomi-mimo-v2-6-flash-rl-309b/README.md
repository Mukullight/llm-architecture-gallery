# Xiaomi MiMo-V2.6-Flash-RL (309B)

**Xiaomi** · Released 2026-09-21 · #106 of 152 (oldest → newest)

> Omnimodal sparse MoE model with the MiMo-V2.5 text backbone and mixed-domain reinforcement learning. The release includes three native MTP layers and a separate five-layer DFlash drafter.

[![Xiaomi MiMo-V2.6-Flash-RL (309B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mimo-2.6-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 309B total, 15B active (4.9% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 152,576 (~152k) |
| License | MIT License |
| Model release date | 2026-09-21 |
| Decoder type | Sparse omnimodal MoE |
| Attention | GQA with sliding-window/global attention |
| Layer mix | 39 sliding-window + 9 global |
| KV cache / token (bf16) | 217.5 KiB · High |
| Key detail | Uses 256 routed experts with top-8 routing, one dense prefix layer, no shared experts, and a 128-token sliding window. |
| Implementation note | Both sliding-window and global attention multiply the projected values by 0.707 before caching them. ([GitHub issue #1140](https://github.com/rasbt/LLMs-from-scratch/issues/1140)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 48T tokens 26T text-stage tokens plus 22T omni-stage tokens. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| Post-training methods | SFT, RLVR, Distillation Short SFT, mixed-task GRPO using tests and agentic graders, and MOPD2 distillation described in the series recipe. ([Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 22.5 Science N/A General 25.9 |
| AA Intelligence Index v5.0.2 | Total score 26.8 Knowledge Work 44.3 Coding 22.5 Science 14.4 General 25.9 |
| AA Intelligence Index v4.3.2 | Total score 37.9 General 32.0 Scientific 23.5 Coding 37.0 Agents 53.9 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 48 |
| $d_{ff}$ (dense FFN width) | 16,384 |
| Experts per MoE layer | 8 of 256 routed |
| $d_{ff}^{(e)}$ (expert width) | 2,048 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 152k |
| Context | 1M |
| KV cache per token | 111,360 values over all layers (217.5 KiB in bf16) |

From the architecture diagram:

- GQA (global) and sliding-window attention in a 6:1 ratio (SWA:global), partial RoPE
- First block uses a dense FFN (width 16,384); the other 47 use MoE with 8 of 256 routed experts (width 2,048) and no shared expert; 15B of 309B active
- Vision/audio encoders and the 5-layer DFlash-style speculative decoder omitted

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 152k and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $n_h$ query heads map onto $n_{kv}$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### Sliding-window attention

Local and global layers alternate 6:1: 6 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 16{,}384$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **39 sliding-window + 9 global**. With a 6:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 7 = 0$, and the sliding-window attention otherwise.

$$
h^{(48)} = \big(\mathrm{Block}_{48} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 111,360 cached values over all layers, 217.5 KiB in bf16.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json)
- [Technical report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/main/MiMo_V2_6_technical_report.pdf)
- [Model license](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/README.md)
- [Estimate memory for Xiaomi MiMo-V2.6-Flash-RL 309B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=xiaomi-mimo-v2-6-flash-rl-309b)

---
Source: [Xiaomi MiMo-V2.6-Flash-RL (309B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/xiaomi-mimo-v2-6-flash-rl-309b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
