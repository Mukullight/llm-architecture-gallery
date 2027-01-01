# LFM2.5 (350M)

**Liquid AI** · Released 2026-05-28 · #75 of 152 (oldest → newest)

> Liquid AI's compact LFM2.5 model combines double-gated LIV convolution blocks with periodic GQA layers.

[![LFM2.5 (350M) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-350m.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-350m.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 350M parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 65,536 (~65k) |
| License | LFM Open License v1.0 |
| Model release date | 2026-05-28 |
| Decoder type | Dense hybrid |
| Attention | LIV convolution blocks plus GQA with QK-Norm |
| Layer mix | 10 LIV conv + 6 GQA |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | GQA appears in layers 3, 6, 9, 11, 13, and 15 of the 16-layer stack. The 4,608-wide feed-forward network follows each sequence mixer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28T tokens The pretraining budget was extended from 10T to 28T tokens. ([Model card](https://huggingface.co/LiquidAI/LFM2.5-350M), [Release post](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)) |
| Post-training methods | RL The release confirms large-scale multi-stage reinforcement learning without a complete breakdown of the alignment methods. ([Release post](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 1,024 |
| $L$ (decoder layers) | 16 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 4,608 |
| $\lvert V\rvert$ (vocabulary) | 65k |
| Context | 32k supported, 128k in config |
| Embedding / output | tied |
| KV cache per token | 6,144 values over all layers (12 KiB in bf16) |

From the architecture diagram:

- Same 16-layer pattern as LFM2.5 1.2B: 10 LIV convolution + 6 GQA layers, each followed by a SwiGLU FFN
- GQA: 16 query heads, 8 KV heads, QK-Norm before RoPE

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 65k and $d_{\text{model}} = 1{,}024$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

LFM2.5 (350M) interleaves softmax attention with linear-time mixers: *LIV convolution blocks plus GQA with QK-Norm*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Token mixer: LIV / gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 1{,}024$, $d_{ff} = 4{,}608$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **10 LIV conv + 6 GQA**.

$$
h^{(16)} = \big(\mathrm{Block}_{16} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 6,144 cached values over all layers, 12 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/)

## Further reading and tools

- [Model configuration](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/config.json)
- [Technical report](https://www.liquid.ai/blog/lfm2-5-350m-no-size-left-behind)
- [Model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/LICENSE)
- [Estimate memory for LFM2.5 350M](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm2-5-350m)

---
Source: [LFM2.5 (350M) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-350m/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
