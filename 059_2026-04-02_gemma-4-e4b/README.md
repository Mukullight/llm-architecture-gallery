# Gemma 4 (E4B)

**Google** · Released 2026-04-02 · #59 of 152 (oldest → newest)

> Larger Gemma 4 edge variant keeps the same multimodal hybrid recipe but doubles width and KV heads for a stronger 128K mobile checkpoint. Uses per-layer embeddings, which add small layer-specific token vectors without scaling the full compute path, so its compute footprint is closer to 4.5B than a full 8B dense model.

[![Gemma 4 (E4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-e4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 8B parameters (4.5B effective) |
| Context (tokens) | 131,072 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, cross-layer KV sharing, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 35 sliding-window + 7 global |
| KV cache / token (bf16) | 56 KiB · Low |
| Key detail | The first 24 layers produce the KV cache for all 42 layers. Each layer uses 2 KV heads and a 10,240-wide GELU MLP. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 7.5 General N/A Scientific 2.6 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,560 |
| $L$ (decoder layers) | 42 |
| $n_h$ (query heads) | 8 |
| $n_{kv}$ (KV heads) | 2 |
| $d_{ff}$ (dense FFN width) | 10,240 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 131,072 |
| Embedding / output | tied |
| KV cache per token | 28,672 values over all layers (56 KiB in bf16) |

From the architecture diagram:

- 5:1 local:global ratio; 8 query heads and 2 KV heads in both layer types
- The first 24 layers produce the KV cache for all 42 layers (cross-layer KV sharing)
- Per-Layer Embeddings after each block; sandwich norm, QK-Norm, GeGLU FFN 10,240

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. Gemma scales the embedding by $\sqrt{d_{\text{model}}}$: Per-layer embeddings (PLE) give every layer $\ell$ its own small token-indexed vector $e^{(\ell)}_{x_t}$, projected and added to the residual stream in that layer. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}560$.

$$
h^{(0)}_t = \sqrt{d_{\text{model}}}\; W_E[x_t]
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $8$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

In a 5:1 pattern, 5 sliding-window layers precede each global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

#### Cross-layer KV sharing

Later layers do not compute their own K/V. They read the cache of an earlier layer $\ell' < \ell$:

$$
K^{(\ell)}, V^{(\ell)} := K^{(\ell')}, V^{(\ell')}
$$

### 4. Feed-forward: GeGLU

A gated MLP with a GELU gate. Biases are omitted. Here $d_{\text{model}} = 2{,}560$, $d_{ff} = 10{,}240$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **35 sliding-window + 7 global**. With a 5:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 6 = 0$, and the cheaper mixer otherwise.

$$
h^{(42)} = \big(\mathrm{Block}_{42} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 28,672 cached values over all layers, 56 KiB in bf16.

Only 20 local and 4 global layers store keys and values. The final 18 layers reuse those tensors.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A71-reusing-kv-tensors-across-layers-to-shrink-the-cache-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/17_gemma4/standalone-gemma4-plus-kvcache.ipynb)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 E4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-e4b)

---
Source: [Gemma 4 (E4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
