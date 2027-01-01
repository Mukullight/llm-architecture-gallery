# Command A+ (218B-A25B)

**Cohere** · Released 2026-05-20 · #73 of 152 (oldest → newest)

> Cohere's open sparse MoE model scales the Command A parallel transformer block to 218B total parameters while keeping 25B active per token.

[![Command A+ (218B-A25B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/command-a-plus.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 218B total, 25B active/token (11.5% active) |
| Context (tokens) | 128K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-05-20 |
| Decoder type | Sparse MoE |
| Attention | 16:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 24 sliding-window + 8 global GQA/MoE |
| KV cache / token (bf16) | 128 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, which Cohere reports gives similar quality to a sequential block with better throughput. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card does not report a pretraining token count. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| Post-training methods | Distillation Quantization-aware distillation (QAD) is confirmed for the W4A4 release. The broader alignment recipe is not disclosed. ([Model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4)) |
| AA Intelligence Index v5.1 | Total score 5.9 Knowledge Work 0.2 Coding 0.2 Science 0.0 General 23.2 |
| AA Intelligence Index v5.0.2 | Total score 6.2 Knowledge Work 0.6 Coding 0.2 Science 1.0 General 23.2 |
| AA Intelligence Index v4.3.2 | Total score 13.1 General 26.4 Scientific 6.1 Coding 19.5 Agents 0.5 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 128 |
| $n_{kv}$ (KV heads) | 8 |
| Experts per MoE layer | 8 of 128 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 128k input, 64k max output |
| Embedding / output | tied |
| KV cache per token | 65,536 values over all layers (128 KiB in bf16) |

From the architecture diagram:

- Parallel block: one LayerNorm feeds attention and MoE side by side, and both outputs join the residual in one add
- GQA and sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers; 128 query heads, 8 KV heads
- MoE: 8 of 128 routed experts plus a 4x-wide shared FFN; the sum is scaled by 1/2
- About 25B of 218B active; final LayerNorm and tied output layer

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: LayerNorm

LayerNorm centres and rescales each token vector, with a learned gain $\gamma$ and bias $\beta$:

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $128$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$. The routed sum and the shared FFN are added and scaled by $\tfrac12$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \tfrac{1}{2}\Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)\Big)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Parallel block: one LN feeds both the attention and the MoE, and both outputs join the residual stream in a single add:

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Attn}\big(\mathrm{LN}(h^{(\ell-1)})\big) + \mathrm{MoE}\big(\mathrm{LN}(h^{(\ell-1)})\big)
$$

### 6. Layer stack

Layer mix: **24 sliding-window + 8 global GQA/MoE**. With a 16:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 17 = 0$, and the cheaper mixer otherwise.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 65,536 cached values over all layers, 128 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{LN}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/config.json)
- [Technical report](https://cohere.com/blog/command-a-plus)
- [Model license](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4/blob/main/README.md)
- [Estimate memory for Command A+ 218B-A25B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=command-a-218b-a25b)

---
Source: [Command A+ (218B-A25B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/command-a-218b-a25b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
