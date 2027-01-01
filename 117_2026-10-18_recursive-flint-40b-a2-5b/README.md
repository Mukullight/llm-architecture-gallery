# Recursive Flint (40B-A2.5B)

**Recursive** · Released 2026-10-18 · #117 of 152 (oldest → newest)

> Recursive's coding model uses two dense FFN layers followed by 47 MoE layers. The active-parameter count includes the output head.

[![Recursive Flint (40B-A2.5B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/recursive-flint.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/recursive-flint.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 39.8B total, 2.5B active (6.3% active) |
| Context (tokens) | 262,144 configured; 512k supported |
| Vocabulary | 150,144 |
| License | Apache License 2.0 |
| Model release date | 2026-10-18 |
| Decoder type | Sparse MoE |
| Attention | GQA with QK-Norm, learned attention sinks, and sliding-window/global attention |
| Layer mix | 35 sliding-window + 14 global GQA |
| KV cache / token (bf16) | 98 KiB · Moderate |
| Key detail | Uses top-6 routing over 256 experts plus one shared expert, with RoPE in local layers, NoPE in global layers, and a local window covering the current token and 512 preceding tokens. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The card describes training from scratch but omits the token count. ([Model card](https://huggingface.co/RecursiveSI/flint)) |
| Post-training methods | SFT, RL The card explicitly lists supervised fine-tuning and reinforcement learning after pretraining and mid-training. ([Model card](https://huggingface.co/RecursiveSI/flint)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 49 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 4 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 6,144 |
| Experts per MoE layer | 6 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 512 |
| Dense-FFN layers before MoE | 2 |
| $\lvert V\rvert$ (vocabulary) | 150,144 |
| Context | 256k in config, 512k reported |
| KV cache per token | 50,176 values over all layers (98 KiB in bf16) |

From the architecture diagram:

- 5:2 local:global sliding-window and GQA with learned attention sinks; window 512; 32 Q heads, 4 KV heads; RoPE local, NoPE global; QK-Norm
- First 2 layers dense FFN (width 6,144); the other 47 use MoE with 6 of 256 routed experts (width 512) plus 1 shared expert (width 1,024); ~2.5B of 39.8B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 150,144 and $d_{\text{model}} = 2{,}048$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

Local and global layers alternate 5:2: 5 sliding-window layers for every 2 global layers. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

#### Attention sinks

A learned per-head logit $s_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{s_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 6{,}144$. It is used in the first 2 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. A shared expert always runs. The first 2 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 512$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **35 sliding-window + 14 global GQA**. Local and global layers repeat in a 5:2 pattern.

$$
h^{(49)} = \big(\mathrm{Block}_{49} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 50,176 cached values over all layers, 98 KiB in bf16.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/RecursiveSI/flint/blob/main/config.json)
- [Technical report](https://recursive.com/updates/introducing-recursive-flint)
- [Model license](https://huggingface.co/RecursiveSI/flint/blob/main/README.md)
- [Estimate memory for Recursive Flint 40B-A2.5B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=recursive-flint-40b-a2-5b)

---
Source: [Recursive Flint (40B-A2.5B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/recursive-flint-40b-a2-5b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
