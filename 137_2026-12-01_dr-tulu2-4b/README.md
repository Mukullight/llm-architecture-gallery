# DR-Tulu2 (4B)

**Ai2** · Released 2026-12-01 · #137 of 152 (oldest → newest)

> Ai2 trained Qwen3.5-4B to search and read sources over multiple turns. The diagram shows its 32-layer language decoder, which uses a dense SwiGLU feed-forward network with an intermediate width of 9,216 in every layer.

[![DR-Tulu2 (4B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dr-tulu2-4b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/dr-tulu2-4b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 4.54B total (including the vision encoder) |
| Context (tokens) | 262,144 in config |
| Vocabulary | 248,320 |
| License | Apache License 2.0 |
| Model release date | 2026-12-01 |
| Decoder type | Dense hybrid |
| Attention | Gated DeltaNet and gated GQA with 16 query heads and 4 KV heads |
| Layer mix | 24 Gated DeltaNet + 8 full GQA |
| KV cache / token (bf16) | 32 KiB · Low |
| Key detail | Every fourth layer uses full attention with RoPE on 64 of each head’s 256 dimensions. The three intervening Gated DeltaNet layers keep a fixed-size recurrent state. Ai2's checkpoint omits the MTP head listed in its config. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed DR-Tulu2 inherits its pretraining from Qwen3.5-4B. The pretraining token count for the 4B checkpoint is undisclosed. ([Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B#model-overview), [Ai2 model card, training details](https://huggingface.co/allenai/DR-Tulu2-4B#training-details)) |
| Post-training methods | RL Ai2 applied DPPO, a variant of GRPO, directly to Qwen3.5-4B in simulated web, science, and finance search environments. Each rollout used a 128K-token context and allowed up to 150 tool calls. ([Ai2 model card, training details](https://huggingface.co/allenai/DR-Tulu2-4B#training-details), [DR Tulu 2 technical report](https://allenai.org/papers/dr-tulu2)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,560 |
| $L$ (decoder layers) | 32 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 4 |
| $d_h$ (head width) | 256 |
| $d_{ff}$ (dense FFN width) | 9,216 |
| $\lvert V\rvert$ (vocabulary) | 248,320 |
| Context | 262,144 configured, 128k during RL |
| Embedding / output | tied |
| KV cache per token | 16,384 values over all layers (32 KiB in bf16) |

From the architecture diagram:

- Qwen3.5-4B backbone: layers 1-3 Gated DeltaNet + SwiGLU, layer 4 gated GQA + SwiGLU, 8 repeats (24 recurrent, 8 full attention)
- Gated GQA: 16 query heads, 4 KV heads, head dim 256, per-head Q/K RMSNorm, partial RoPE on 25% of dims, sigmoid output gate
- Gated DeltaNet: 16 Q/K heads, 32 V heads, head dim 128, conv kernel 4 with SiLU, per-head Q/K L2 norm, SiLU output gate
- Dense SwiGLU width 9,216; tied output layer

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 248,320 and $d_{\text{model}} = 2{,}560$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

DR-Tulu2 (4B) interleaves softmax attention with linear-time mixers: *Gated DeltaNet and gated GQA with 16 query heads and 4 KV heads*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 256$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}560$, $d_{ff} = 9{,}216$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{FFN}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **24 Gated DeltaNet + 8 full GQA**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the linear-time mixer otherwise.

$$
h^{(32)} = \big(\mathrm{Block}_{32} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 16,384 cached values over all layers, 32 KiB in bf16.

Only the eight full-attention layers grow the KV cache. Each stores a key and a value with 256 elements for each of its four KV heads. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/allenai/DR-Tulu2-4B/blob/main/config.json)
- [Technical report](https://allenai.org/papers/dr-tulu2)
- [Model license](https://www.apache.org/licenses/LICENSE-2.0)
- [Estimate memory for DR-Tulu2 4B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=dr-tulu2-4b)

---
Source: [DR-Tulu2 (4B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/dr-tulu2-4b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
