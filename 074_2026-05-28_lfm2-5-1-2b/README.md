# LFM2.5 (1.2B)

**Liquid AI** · Released 2026-05-28 · #74 of 152 (oldest → newest)

> Liquid AI's 1.2B LFM2.5 model keeps the 16-layer hybrid LIV convolution and GQA stack at a wider hidden size.

[![LFM2.5 (1.2B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-1-2b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/lfm2-5-1-2b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.2B parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 65,536 (~65k) |
| License | LFM Open License v1.0 |
| Model release date | 2026-05-28 |
| Decoder type | Dense hybrid |
| Attention | LIV convolution blocks plus GQA with QK-Norm |
| Layer mix | 10 LIV conv + 6 GQA |
| KV cache / token (bf16) | 12 KiB · Very low |
| Key detail | GQA appears in layers 3, 6, 9, 11, 13, and 15 of the 16-layer stack. Its feed-forward intermediate width is 8,192. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 28T tokens Pretraining budget for the 1.2B base used by the Thinking checkpoint. ([Model card](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking)) |
| Post-training methods | SFT, DPO, RLVR The Thinking variant uses SFT, DPO, and domain-specific RL with verifiable rewards; the final recipe also merges RL checkpoints. ([Release post](https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)) |
| AA Intelligence Index v4.3.2 | Total score 5.2 General N/A Scientific 3.1 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 16 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 8,192 |
| $\lvert V\rvert$ (vocabulary) | 65k |
| Context | 32k supported, 128k in config |
| Embedding / output | tied |
| KV cache per token | 6,144 values over all layers (12 KiB in bf16) |

From the architecture diagram:

- 16 layers, each a sequence mixer followed by a SwiGLU FFN: 10 LIV convolution layers and 6 GQA layers (pattern 2 conv + 1 attn repeated, then 1 conv + 1 attn, ending with 1 conv)
- GQA: 32 query heads, 8 KV heads, QK-Norm (RMSNorm before RoPE)

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 65k and $d_{\text{model}} = 2{,}048$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

LFM2.5 (1.2B) interleaves softmax attention with linear-time mixers: *LIV convolution blocks plus GQA with QK-Norm*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 8{,}192$. In formula form:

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

- [Model configuration](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking/blob/main/config.json)
- [Technical report](https://www.liquid.ai/blog/lfm2-5-1-2b-thinking-on-device-reasoning-under-1gb)
- [Model license](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking/blob/main/LICENSE)
- [Estimate memory for LFM2.5 1.2B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=lfm2-5-1-2b)

---
Source: [LFM2.5 (1.2B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/lfm2-5-1-2b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
