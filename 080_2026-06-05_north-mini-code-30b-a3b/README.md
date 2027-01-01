# North Mini Code (30B-A3B)

**Cohere** · Released 2026-06-05 · #80 of 152 (oldest → newest)

> Cohere's compact agentic coding MoE adapts the parallel Cohere2-MoE block to a 30B total, 3B active model.

[![North Mini Code (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 256K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-06-05 |
| Decoder type | Sparse MoE |
| Attention | 8:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 36 sliding-window + 13 global GQA/MoE |
| KV cache / token (bf16) | 98 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, with RoPE in sliding-window layers, NoPE in global layers, and top-8 routing over 128 experts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card and release article do not report a pretraining token count. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| Post-training methods | SFT, RLVR Two-stage cascaded SFT followed by asynchronous RL with verifiable rewards for coding agents. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| AA Intelligence Index v5.1 | Total score 3.3 Knowledge Work 0.6 Coding 0.1 Science 0.0 General 12.3 |
| AA Intelligence Index v5.0.2 | Total score 3.4 Knowledge Work 0.7 Coding 0.1 Science 0.4 General 12.3 |
| AA Intelligence Index v4.3.2 | Total score 9.9 General 15.9 Scientific 5.7 Coding 19.6 Agents 0.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. Context window: 256K input, 64K output tokens.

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

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **36 sliding-window + 13 global GQA/MoE**. With a 8:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 9 = 0$, and the cheaper mixer otherwise.

$$
h^{(L)} = \big(\mathrm{Block}_L \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (bf16, from the fact sheet): 98 KiB · Moderate. For softmax-attention layers it is $2\, n_{kv}\, d_h$ values per layer.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)
- [Model license](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/README.md)
- [Estimate memory for North Mini Code 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=north-mini-code-30b-a3b)

---
Source: [North Mini Code (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/north-mini-code-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
