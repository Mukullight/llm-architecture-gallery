# Grok 2.5 (270B)

**xAI** · Released 2025-08-22 · #27 of 152 (oldest → newest)

> Grok 2.5 runs one shared feed-forward network and two of its eight routed experts for each token. Its estimated 115B active parameters include the input embedding and output matrices.

[![Grok 2.5 (270B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/grok-2-5-270b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/grok-2-5-270b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 270B total, 115B active (42.6% active) |
| Context (tokens) | 131,072 |
| License | Grok 2 Community License Agreement |
| Model release date | 2025-08-22 |
| Decoder type | Sparse MoE |
| Attention | GQA |
| Layer mix | 64 GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | Both the shared feed-forward network and the routed experts use gated GELU (GEGLU). Each block adds the shared output to the weighted expert output and divides the sum by √2. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The released Grok 2 checkpoint does not publish its training-data size. ([Grok 2 model card](https://huggingface.co/xai-org/grok-2)) |
| Post-training methods | Not disclosed The release is post-trained, but its model card does not specify SFT, DPO, or reward methods. ([Grok 2 model card](https://huggingface.co/xai-org/grok-2)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 64 |
| Experts per MoE layer | 2 of 8 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 16,384 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 131,072 |
| KV cache per token | 131,072 values over all layers (256 KiB in bf16) |

From the architecture diagram:

- Experts and the shared dense FFN use GeGLU, not SwiGLU
- 2 of 8 routed experts per token plus an always-on shared dense FFN; the sum is divided by sqrt(2)
- About 115B active parameters: 51.5B in selected experts and 51.5B in the shared FFNs

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 131k and $d_{\text{model}} = 8{,}192$.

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

### 4. Feed-forward: GeGLU

A gated MLP with a GELU gate. Biases are omitted:

$$
\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2
$$

### 4b. Mixture of experts

Each MoE layer holds $8$ expert FFNs (GeGLU). A router scores them and sends each token to the top $2$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 16{,}384$. The routed sum and the shared FFN are added and divided by $\sqrt 2$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{8},\, 2),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \tfrac{1}{\sqrt 2}\Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)\Big)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **64 GQA**.

$$
h^{(64)} = \big(\mathrm{Block}_{64} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 131,072 cached values over all layers, 256 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A710-grok-25)
- [Model configuration](https://huggingface.co/xai-org/grok-2/blob/main/config.json)
- [Model license](https://huggingface.co/xai-org/grok-2/blob/main/README.md)
- [Estimate memory for Grok 2.5 270B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=grok-2-5-270b)

---
Source: [Grok 2.5 (270B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/grok-2-5-270b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
