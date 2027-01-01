# Marin Mochi (535B-A23B)

**Open Athena** · Released 2026-11-17 · #130 of 152 (oldest → newest)

> Marin's base model combines latent MoE with gated grouped-query attention. Every fourth layer attends to the full context. The other layers use a 2,048-token window.

[![Marin Mochi (535B-A23B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/marin-mochi-535b-a23b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 535.48B total, 22.76B active non-embedding (4.3% active) |
| Context (tokens) | 262,144 |
| Vocabulary | 128,256 (~128k) |
| License | OpenMDW 1.1 |
| Model release date | 2026-11-17 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE. |
| Layer mix | 36 sliding-window + 12 global GQA |
| KV cache / token (bf16) | 252 KiB · High |
| Key detail | Each token uses 8 of 384 routed SwiGLU experts at half width (3,072 dimensions) and 2 shared experts at full width (6,144). Kernel-4 short convolutions act on the keys, the attention output, and the MoE output. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 18.2T tokens The pretraining run extended context from 4k to 16k, then 65k and 262k tokens. The final checkpoint is step 393,491. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/), [Marin Mochi model card](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B)) |
| Post-training methods | None (base model) All 57 released checkpoints are base models from the pretraining run. ([Open Athena checkpoint release](https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. Context window: 262,144 tokens.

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

Marin Mochi (535B-A23B) interleaves softmax attention with linear-time mixers: *Gated GQA with exclusive self-attention (XSA). Local layers apply RoPE to half of each head, and global layers use NoPE.*.

#### Attention: GQA (grouped-query attention)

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

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Exclusive self-attention (XSA)

The output removes its component along the token's own value vector, so attention carries only information from other tokens:

$$
o_t \leftarrow o_t - \frac{o_t^{\top} v_t}{\lVert v_t\rVert^2}\, v_t
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $E$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $k$. A shared expert always runs. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum:

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{E},\, k),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **36 sliding-window + 12 global GQA**.

$$
h^{(L)} = \big(\mathrm{Block}_L \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (bf16, from the fact sheet): 252 KiB · High. For softmax-attention layers it is $2\, n_{kv}\, d_h$ values per layer.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://marin.community/blog/2026/11/09/marin-535b-architecture/#architecture)
- [Model configuration](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/config.json)
- [Technical report](https://marin.community/blog/2026/11/09/marin-535b-architecture/)
- [Model license](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/blob/main/LICENSE)
- [Estimate memory for Marin Mochi 535B-A23B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=marin-mochi-535b-a23b)

---
Source: [Marin Mochi (535B-A23B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
