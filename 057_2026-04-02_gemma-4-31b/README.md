# Gemma 4 (31B)

**Google** · Released 2026-04-02 · #57 of 152 (oldest → newest)

> Dense Gemma 4 scales the family to a 256K-context multimodal checkpoint without changing the core local-global recipe much.

[![Gemma 4 (31B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-31b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-4-31b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30.7B parameters |
| Context (tokens) | 262,144 |
| Vocabulary | 262,144 (~262k) |
| License | Apache License 2.0 |
| Model release date | 2026-04-02 |
| Decoder type | Dense |
| Attention | GQA with QK-Norm, unified K/V on global layers, p-RoPE on global layers, and 5:1 sliding-window/global attention |
| Layer mix | 50 sliding-window + 10 global |
| KV cache / token (bf16) | 850 KiB (compact global K=V layout) · Very high |
| Key detail | Carries Gemma's unusual pre/post-norm stack into a larger 31B dense model with 256K context. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed No per-model pretraining-token count is published. ([Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| Post-training methods | Instruction tuning IT variant; the report refers to Gemma 3-like post-training without itemizing alignment stages. ([Gemma 4 report](https://arxiv.org/html/2607.02770)) |
| AA Intelligence Index v4.3.2 | Total score 13.9 General N/A Scientific 5.9 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,376 |
| $L$ (decoder layers) | 60 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 16 in local layers, 4 in global layers |
| $d_{ff}$ (dense FFN width) | 21,504 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 262,144 |
| Embedding / output | tied |
| KV cache per token | 435,200 values over all layers (850 KiB in bf16) |

From the architecture diagram:

- 5:1 local:global ratio; local layers have 32 query heads and 16 KV heads, global layers 32 query heads and 4 KV heads
- Full RoPE in local layers, partial RoPE in global layers; QK-Norm; sandwich norm
- GeGLU FFN with intermediate size 21,504

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. Gemma scales the embedding by $\sqrt{d_{\text{model}}}$: Here $|V| \approx$ 262k and $d_{\text{model}} = 5{,}376$.

$$
h^{(0)}_t = \sqrt{d_{\text{model}}}\; W_E[x_t]
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $n_{kv}$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Local layers use 16 KV heads and global layers 4. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

### 4. Feed-forward: GeGLU

A gated MLP with a GELU gate. Biases are omitted. Here $d_{\text{model}} = 5{,}376$, $d_{ff} = 21{,}504$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. OLMo places RMSNorm on the sublayer output, inside the residual branch (post-norm). It does not normalize the input:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{RMSNorm}\big(\mathrm{Mix}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{RMSNorm}\big(\mathrm{FFN}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **50 sliding-window + 10 global**. With a 5:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 6 = 0$, and the cheaper mixer otherwise.

$$
h^{(60)} = \big(\mathrm{Block}_{60} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 435,200 cached values over all layers, 850 KiB in bf16.

The compact layout stores the shared global projection plus the rotated quarter of each key. Storing separate global keys and values takes 880 KiB per token across the decoder before window eviction.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A723-gemma-4)
- [Model configuration](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json)
- [Technical report](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Model license](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Estimate memory for Gemma 4 31B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-4-31b)

---
Source: [Gemma 4 (31B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-31b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
