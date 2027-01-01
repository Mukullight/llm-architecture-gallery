# Tiny Aya (3.35B)

**Cohere** · Released 2026-02-13 · #47 of 152 (oldest → newest)

> Compact multilingual model from Cohere with a rare parallel transformer block.

[![Tiny Aya (3.35B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tiny-aya-3-35b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 3.35B parameters |
| Context (tokens) | 8,192 |
| License | Creative Commons Attribution-NonCommercial 4.0 |
| Model release date | 2026-02-13 |
| Decoder type | Dense |
| Attention | GQA with 3:1 sliding-window attention |
| Layer mix | 27 sliding-window + 9 global |
| KV cache / token (bf16) | 72 KiB · Low |
| Key detail | Runs attention and the MLP in parallel while mixing RoPE with NoPE. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens Pretraining budget for Tiny Aya Base. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| Post-training methods | SFT, Preference tuning, Model merging Global and regional variants add SFT; Global adds minimal preference tuning, and regional releases merge checkpoints. Tiny Aya Base precedes these stages. ([Technical report](https://arxiv.org/html/2603.11510v1)) |
| AA Intelligence Index v4.3.2 | Total score 4.8 General N/A Scientific 2.6 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 36 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 4 |
| $d_{ff}$ (dense FFN width) | 11,008 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 8,192 |
| Embedding / output | tied |
| KV cache per token | 36,864 values over all layers (72 KiB in bf16) |

From the architecture diagram:

- Parallel block: one LayerNorm feeds both attention and the FFN, and both outputs are added to the residual together
- LayerNorm (not RMSNorm) in the blocks and before the tied output layer
- GQA and sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}048$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: LayerNorm

LayerNorm centres and rescales each token vector, with a learned gain $\gamma$ and bias $\beta$:

$$
\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \quad \mu = \tfrac{1}{d}\textstyle\sum_i x_i,\; \sigma^2 = \tfrac{1}{d}\textstyle\sum_i (x_i-\mu)^2
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

In a 3:1 pattern, 3 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 11{,}008$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Parallel block: one LN feeds both the attention and the FFN, and both outputs join the residual stream in a single add:

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Attn}\big(\mathrm{LN}(h^{(\ell-1)})\big) + \mathrm{FFN}\big(\mathrm{LN}(h^{(\ell-1)})\big)
$$

### 6. Layer stack

Layer mix: **27 sliding-window + 9 global**. With a 3:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 4 = 0$, and the cheaper mixer otherwise.

$$
h^{(36)} = \big(\mathrm{Block}_{36} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 36,864 cached values over all layers, 72 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{LN}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight#%C2%A710-tiny-aya-a-335b-model-with-strong-multilingual-support)
- [Model configuration](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2603.11510)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/15_tiny-aya)
- [Model license](https://huggingface.co/CohereLabs/tiny-aya-base/blob/main/README.md)
- [Estimate memory for Tiny Aya 3.35B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tiny-aya-3-35b)

---
Source: [Tiny Aya (3.35B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tiny-aya-3-35b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
