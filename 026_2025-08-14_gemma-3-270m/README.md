# Gemma 3 (270M)

**Google** · Released 2025-08-14 · #26 of 152 (oldest → newest)

> Tiny Gemma 3 variant that preserves the family's local-global attention recipe at a toy scale.

[![Gemma 3 (270M) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-270m.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gemma-3-270m.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 270M parameters |
| Context (tokens) | 32,768 |
| Vocabulary | 262,144 (~262k) |
| License | Gemma Terms of Use + Gemma Prohibited Use Policy |
| Model release date | 2025-08-14 |
| Decoder type | Dense |
| Attention | Multi-query attention with QK-Norm and 5:1 sliding-window/global attention |
| Layer mix | 15 sliding-window + 3 global |
| KV cache / token (bf16) | 18 KiB · Very low |
| Key detail | Keeps the Gemma 3 stack shape while shrinking down to 4 attention heads, a single KV head, and the same 262k vocabulary. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 6T tokens Pretraining budget for the 270M model. ([Gemma 3 270M model card](https://huggingface.co/google/gemma-3-270m)) |
| Post-training methods | Instruction tuning An IT checkpoint accompanies the pretrained model; its specific alignment stages are not disclosed. ([Gemma 3 270M release](https://developers.googleblog.com/en/introducing-gemma-3-270m/)) |
| AA Intelligence Index v4.3.2 | Total score 5.1 General N/A Scientific 1.8 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 640 |
| $L$ (decoder layers) | 18 |
| $n_h$ (query heads) | 4 |
| $n_{kv}$ (KV heads) | 1 |
| $d_{ff}$ (dense FFN width) | 2,048 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 32,768 |
| Embedding / output | tied |
| KV cache per token | 9,216 values over all layers (18 KiB in bf16) |

From the architecture diagram:

- 4 query heads share 1 KV head (multi-query attention)
- Sandwich norm: Pre- and Post-RMSNorm around attention and the GeGLU FFN
- 5:1 local:global sliding-window pattern, QK-Norm, RoPE

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. Gemma scales the embedding by $\sqrt{d_{\text{model}}}$: Here $|V| \approx$ 262k and $d_{\text{model}} = 640$.

$$
h^{(0)}_t = \sqrt{d_{\text{model}}}\; W_E[x_t]
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MQA (multi-query attention)

All query heads share a single key/value head ($n_{kv} = 1$). Here $n_h = 4$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{1} = \bar h\, W^K_{1},\quad V_{1} = \bar h\, W^V_{1},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{1}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{1},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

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

A gated MLP with a GELU gate. Biases are omitted. Here $d_{\text{model}} = 640$, $d_{ff} = 2{,}048$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{GELU}(x W_1) \odot x W_3\big) W_2
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **15 sliding-window + 3 global**. With a 5:1 ratio, layer $\ell$ uses global/full attention when $\ell \bmod 6 = 0$, and the cheaper mixer otherwise.

$$
h^{(18)} = \big(\mathrm{Block}_{18} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 9,216 cached values over all layers, 18 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison#%C2%A74-mistral-small-31)
- [Model configuration](https://huggingface.co/google/gemma-3-270m/blob/main/config.json)
- [Technical report](https://arxiv.org/pdf/2503.19786)
- [From-scratch implementation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/12_gemma3)
- [Model license](https://ai.google.dev/gemma/prohibited_use_policy)
- [Estimate memory for Gemma 3 270M](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gemma-3-270m)

---
Source: [Gemma 3 (270M) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-3-270m/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
