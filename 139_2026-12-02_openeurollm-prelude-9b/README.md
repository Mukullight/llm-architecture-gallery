# OpenEuroLLM Prelude (9B)

**OpenEuroLLM** · Released 2026-12-02 · #139 of 152 (oldest → newest)

> Prelude is OpenEuroLLM’s first official base model. Its 36-layer dense decoder follows the Qwen3 architecture with grouped-query attention, QK-Norm, and SwiGLU.

[![OpenEuroLLM Prelude (9B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/openeurollm-prelude-9b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/openeurollm-prelude-9b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 9.095B total |
| Context (tokens) | 262,144 |
| Vocabulary | 262,145 |
| License | Apache License 2.0 |
| Model release date | 2026-12-02 |
| Decoder type | Dense |
| Attention | GQA with 32 query heads, 8 KV heads, and QK-Norm |
| Layer mix | 36 GQA |
| KV cache / token (bf16) | 144 KiB · Moderate |
| Key detail | Prelude pairs a 262,145-token vocabulary and untied embeddings with a 4,096-wide decoder and a 12,288-wide SwiGLU intermediate layer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Approximately 10T tokens OpenEuroLLM trained the base model on Leonardo with a 4,096-token sequence length. The mix includes English, code, math, and text across the consortium’s 36 target languages. ([OpenEuroLLM Prelude announcement](https://openeurollm.eu/blog/prelude-announcement), [Prelude base model card](https://huggingface.co/openeurollm/prelude-base)) |
| Post-training methods | None (base model) This entry covers the base checkpoint. OpenEuroLLM released it without instruction tuning or alignment. ([OpenEuroLLM Prelude announcement](https://openeurollm.eu/blog/prelude-announcement)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 36 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 12,288 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 4k pretraining, 256k extended |
| KV cache per token | 73,728 values over all layers (144 KiB in bf16) |

From the architecture diagram:

- Plain pre-norm decoder: GQA with 32 heads and 8 KV heads, QK-Norm, RoPE
- Dense SwiGLU FFN, 4,096 to 3 x 4,096 = 12,288

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 4{,}096$, $d_{ff} = 12{,}288$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **36 GQA**.

$$
h^{(36)} = \big(\mathrm{Block}_{36} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 73,728 cached values over all layers, 144 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 36 \cdot 8 \cdot 128 = 73{,}728
$$

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/openeurollm/prelude-base/blob/main/config.json)
- [Technical report](https://openeurollm.eu/blog/prelude-announcement)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for OpenEuroLLM Prelude 9B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=openeurollm-prelude-9b)

---
Source: [OpenEuroLLM Prelude (9B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/openeurollm-prelude-9b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
