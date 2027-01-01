# Nanbeige 4.3 (33B)

**BOSS Zhipin** · Released 2026-10-24 · #120 of 152 (oldest → newest)

> Dense model for coding and tool-use agents, with a 52-layer Llama-style decoder and a 524,288-token context.

[![Nanbeige 4.3 (33B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-3-33b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/nanbeige-4-3-33b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 33B parameters |
| Context (tokens) | 524,288 |
| Vocabulary | 166,912 (~167k) |
| License | Apache License 2.0 |
| Model release date | 2026-10-24 |
| Decoder type | Dense |
| Attention | GQA with RoPE |
| Layer mix | 52 GQA |
| KV cache / token (bf16) | 208 KiB · High |
| Key detail | Uses 52 distinct decoder layers with 56 query heads, 8 KV heads, and untied input and output embeddings. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model and base-model cards do not disclose the pretraining token count for Nanbeige4.3-33B-Base. ([Nanbeige 4.3 base model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-Base), [Nanbeige 4.3 model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)) |
| Post-training methods | Not disclosed The released chat model is derived from Nanbeige4.3-33B-Base, but its model card does not specify the post-training methods. ([Nanbeige 4.3 model card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)) |
| AA Intelligence Index v5.1 | Total score N/A Knowledge Work N/A Coding 18.1 Science N/A General 23.8 |
| AA Intelligence Index v5.0.2 | Total score 20.4 Knowledge Work 32.7 Coding 18.1 Science 6.8 General 23.8 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 7,168 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 56 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $d_{ff}$ (dense FFN width) | 22,016 |
| $\lvert V\rvert$ (vocabulary) | 167k |
| Context | 524,288 |
| KV cache per token | 106,496 values over all layers (208 KiB in bf16) |

From the architecture diagram:

- Plain pre-norm decoder: GQA with 56 Q heads and 8 KV heads (group size 7), head dim 128, RoPE
- Dense SwiGLU FFN, width 22,016

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 167k and $d_{\text{model}} = 7{,}168$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $56$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 7{,}168$, $d_{ff} = 22{,}016$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **52 GQA**.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 106,496 cached values over all layers, 208 KiB in bf16.

Every layer caches one key and one value vector per KV head:

$$
2 \cdot L \cdot n_{kv} \cdot d_h = 2 \cdot 52 \cdot 8 \cdot 128 = 106{,}496
$$

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/config.json)
- [Model license](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/README.md)
- [Estimate memory for Nanbeige 4.3 33B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=nanbeige-4-3-33b)

---
Source: [Nanbeige 4.3 (33B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-3-33b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
