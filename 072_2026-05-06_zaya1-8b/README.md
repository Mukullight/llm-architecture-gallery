# ZAYA1-8B (8.4B)

**Zyphra** · Released 2026-05-06 · #72 of 152 (oldest → newest)

> Zyphra's compact reasoning MoE pairs CCA/GQA attention updates with top-1 routed expert FFN updates to keep fewer than 1B parameters active per token.

[![ZAYA1-8B (8.4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/zaya1-8b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/zaya1-8b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8.4B total, 760M active/token (9% active) |
| Context (tokens) | 131,072 |
| Vocabulary | 262,272 |
| License | Apache License 2.0 |
| Model release date | 2026-05-06 |
| Decoder type | Sparse MoE |
| Attention | CCA with 4:1 GQA, RoPE, and Q/K L2 norm |
| Layer mix | 40 CCA/GQA attention + 40 top-1 MoE FFN entries |
| KV cache / token (bf16) | 40 KiB · Low |
| Key detail | Key detail is CCA/GQA attention, which performs attention in a compressed latent space while keeping a 4:1 GQA layout. Sidenote: the config lists 80 alternating layer entries, equivalent to 40 CCA/GQA attention updates paired with 40 top-1 MoE FFN updates. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 12T tokens + 1.2T mid-training tokens Base phases consume 8T + 4T; 32K mid-training adds 1.2T. The separate SFT stage consumes 660B tokens. ([Technical report](https://arxiv.org/html/2605.05365v1)) |
| Post-training methods | SFT, RLVR, RLHF SFT, three verifiable reasoning RL stages, then behavioral RLHF for chat and instruction following. ([Technical report](https://arxiv.org/html/2605.05365v1)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 40 |
| Experts per MoE layer | 1 of 16 routed |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 131,072 |
| Embedding / output | tied |
| KV cache per token | 20,480 values over all layers (40 KiB in bf16) |

From the architecture diagram:

- Compressed Convolutional Attention (CCA) with a 4:1 GQA layout, QK-Norm and partial RoPE
- MoE with top-1 routing over 16 experts (intermediate 4,096), about 760M of 8.4B parameters active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}048$.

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

#### QK-Norm

Queries and keys are L2-normalized (or clipped) per head before the dot product:

$$
\hat q = \frac{q}{\lVert q\rVert_2},\quad \hat k = \frac{k}{\lVert k\rVert_2},\qquad S_{ts} = \tau\, \hat q_t^{\top}\hat k_s
$$

#### CCA (compressed convolutional attention)

Q, K and V are projected down to a latent width $d_c < d_{\text{model}}$. Attention then runs entirely in that compressed space, still in a 4:1 GQA layout:

$$
\tilde Q = \bar h W^{Q}_{c},\; \tilde K = \bar h W^{K}_{c},\; \tilde V = \bar h W^{V}_{c}\in\mathbb{R}^{T\times d_c},\qquad O = \mathrm{softmax}\big(\tilde Q\tilde K^\top/\sqrt{d_h} + M\big)\tilde V\, W^{O}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $16$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $1$. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{16},\, 1),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **40 CCA/GQA attention + 40 top-1 MoE FFN entries**. With a 4:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 5 = 0$, and the cheaper mixer otherwise.

$$
h^{(40)} = \big(\mathrm{Block}_{40} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 20,480 cached values over all layers, 40 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CCA](https://sebastianraschka.com/llm-architecture-gallery/compressed-convolutional-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A74-compressed-convolutional-attention-zaya1-8b)
- [Model configuration](https://huggingface.co/Zyphra/ZAYA1-8B/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2605.05365)
- [Model license](https://huggingface.co/Zyphra/ZAYA1-8B/blob/main/README.md)
- [Estimate memory for ZAYA1-8B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=zaya1-8b)

---
Source: [ZAYA1-8B (8.4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/zaya1-8b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
