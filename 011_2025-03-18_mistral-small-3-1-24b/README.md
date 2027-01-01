# Mistral Small 3.1 (24B)

**Mistral AI** · Released 2025-03-18 · #11 of 152 (oldest → newest)

> Fast dense 24B model that drops the sliding-window setup used in older Mistral releases.

[![Mistral Small 3.1 (24B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-1-small-24b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/mistral-3-1-small-24b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 24B parameters |
| Context (tokens) | 131,072 |
| Vocabulary | 131,072 |
| License | Apache License 2.0 |
| Model release date | 2025-03-18 |
| Decoder type | Dense |
| Attention | GQA with 32 query heads and 8 KV heads |
| Layer mix | 40 GQA |
| KV cache / token (bf16) | 160 KiB · Moderate |
| Key detail | Latency-focused design with a smaller KV cache and fewer layers than Gemma 3 27B. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No pretraining-token total is given for this version. ([Mistral Small 3.1 Instruct model card](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)) |
| Post-training methods | Instruction tuning The released Instruct counterpart is instruction-tuned; the detailed supervised, preference, or RL recipe is not specified. ([Mistral Small 3.1 Instruct model card](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 0.4 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 7.1 General 12.8 Scientific 2.2 Coding 13.9 Agents 0.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,120 |
| $L$ (decoder layers) | 40 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 32,768 |
| $\lvert V\rvert$ (vocabulary) | 131,072 |
| Context | 131,072 |
| KV cache per token | 81,920 values over all layers (160 KiB in bf16) |

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131,072 and $d_{\text{model}} = 5{,}120$.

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

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 5{,}120$, $d_{ff} = 32{,}768$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **40 GQA**.

$$
h^{(40)} = \big(\mathrm{Block}_{40} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 81,920 cached values over all layers, 160 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A74-mistral-small-31)
- [Model configuration](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503/blob/main/config.json)
- [Technical report](https://mistral.ai/news/mistral-small-3-1)
- [Model license](https://mistral.ai/news/mistral-small-3-1)
- [Estimate memory for Mistral Small 3.1 24B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=mistral-small-3-1-24b)

---
Source: [Mistral Small 3.1 (24B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/mistral-small-3-1-24b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
