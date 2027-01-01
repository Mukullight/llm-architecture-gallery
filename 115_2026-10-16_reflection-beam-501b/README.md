# Reflection Beam (501B)

**Reflection** · Released 2026-10-16 · #115 of 152 (oldest → newest)

> Text-only MoE decoder with three dense FFN layers followed by 49 expert layers. Each MoE layer activates 8 of 256 experts without a shared expert.

[![Reflection Beam (501B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/reflection-beam.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/reflection-beam.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 501.3B total, 23.4B active (4.7% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 151,936 (~152k) |
| License | Apache License 2.0 |
| Model release date | 2026-10-16 |
| Decoder type | Sparse MoE |
| Attention | Gated GQA with QK-Norm and sliding-window/global attention |
| Layer mix | 43 sliding-window + 9 global GQA |
| KV cache / token (bf16) | 208 KiB · High |
| Key detail | Combines 512-token local RoPE attention with global NoPE and query scaling. Uses sandwich RMSNorm, depth-scaled residuals, and a final logit softcap of 30. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card describes the text/code corpus and mid-training sources without a token count. ([Model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B)) |
| Post-training methods | RL RL environments cover coding, agentic tasks, and STEM; the full recipe is not disclosed. ([Model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B)) |
| AA Intelligence Index v5.1 | Total score 15.4 Knowledge Work 27.7 Coding 4.3 Science 0.5 General 29.2 |
| AA Intelligence Index v5.0.2 | Total score 17.7 Knowledge Work 26.3 Coding 4.3 Science 10.9 General 29.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,120 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 48 |
| $n_{kv}$ (KV heads) | 8 |
| $d_{ff}$ (dense FFN width) | 20,480 |
| Experts per MoE layer | 8 of 256 routed |
| $d_{ff}^{(e)}$ (expert width) | 2,560 |
| Dense-FFN layers before MoE | 3 |
| $\lvert V\rvert$ (vocabulary) | 152k |
| Context | 1M |
| KV cache per token | 106,496 values over all layers (208 KiB in bf16) |

From the architecture diagram:

- 5:1 local:global sliding-window and gated GQA; 48 Q heads, 8 KV heads; RoPE local, NoPE global; QK-Norm
- Sandwich norm: Pre- and Post-RMSNorm around attention and MoE
- First 3 blocks dense FFN (width 20,480); the rest MoE with 8 of 256 routed experts (width 2,560), no shared expert; 23B of 501B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 152k and $d_{\text{model}} = 5{,}120$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $48$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

Local and global layers alternate 5:1: 5 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 5{,}120$, $d_{ff} = 20{,}480$. It is used in the first 3 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. The first 3 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}560$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **43 sliding-window + 9 global GQA**. With a 5:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 6 = 0$, and the sliding-window attention otherwise.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 106,496 cached values over all layers, 208 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/main/config.json)
- [Model license](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/main/LICENSE)
- [Estimate memory for Reflection Beam 501B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=reflection-beam-501b)

---
Source: [Reflection Beam (501B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/reflection-beam-501b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
