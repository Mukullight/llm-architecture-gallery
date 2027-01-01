# Muse Glimmer 1.5 (30B)

**Meta** · Released 2026-12-18 · #146 of 152 (oldest → newest)

> Meta kept the 52-layer text decoder architecture from Muse Glimmer 1.0 and increased the context window from 131,072 to 1,048,576 tokens. The new vision encoder also accepts video.

[![Muse Glimmer 1.5 (30B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-1-5-30b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/muse-glimmer-1-5-30b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 29.6B parameters (including perception encoder) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 202,048 (~202k) |
| License | Apache License 2.0 |
| Model release date | 2026-12-18 |
| Decoder type | Dense |
| Attention | Gated GQA with scaleless QK-Norm, local-only RoPE, global NoPE, and 3:1 sliding-window/global attention |
| Layer mix | 39 sliding-window + 13 global gated GQA |
| KV cache / token (bf16) | 52 KiB · Low |
| Key detail | Each group of 4 layers starts with 3 layers that use RoPE and a 2,048-token sliding window. The 4th layer attends to the full sequence without positional embeddings. |
| Implementation note | The 52 KiB per token includes all 52 layers. Once the sliding windows fill up, only the 13 global layers need more space. With a rolling cache, each additional token then adds 13 KiB in BF16. ([Meta's architecture overview](https://dev.meta.ai/docs/muse-glimmer#architecture)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Meta lists public data, third-party data, and data from its products and services. The model card gives no pretraining token count. ([Muse Glimmer 1.5 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#muse-glimmer-15-model-overview)) |
| Post-training methods | Distillation Meta distilled Muse Glimmer 1.5 from Muse Wonder. For the INT4 and NVFP4 versions, Meta used quantization-aware distillation from the BF16 model. ([Meta's comparison of Muse Glimmer versions](https://dev.meta.ai/docs/muse-glimmer), [Quantized checkpoints](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#optimized-for-local-deployments)) |
| AA Intelligence Index v5.1 | Total score 31.0 Knowledge Work 51.2 Coding 29.7 Science 11.5 General 31.5 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 6,656 |
| $L$ (decoder layers) | 52 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 2 |
| $w$ (sliding window) | 2,048 tokens |
| $d_{ff}$ (dense FFN width) | 19,968 |
| $\lvert V\rvert$ (vocabulary) | 202k |
| Context | 1M |
| KV cache per token | 26,624 values over all layers (52 KiB in bf16) |

From the architecture diagram:

- Scaleless RMSNorm after the token embedding; scaleless QK-Norm
- 3:1 local:global gated GQA; local layers use a 2,048-token window and RoPE, global layers NoPE; 32 query heads and 2 KV heads in both
- Sandwich norm (pre- and post-RMSNorm) around attention and FFN; SwiGLU FFN 6,656 to 19,968
- Image and video encoder omitted

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 202k and $d_{\text{model}} = 6{,}656$. The embedding then passes through a scaleless (no learned $\gamma$) RMSNorm before the first block:

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h^{(0)}_t \leftarrow \mathrm{RMSNorm}\big(h^{(0)}_t\big)
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

A scaleless RMSNorm (no learned $\gamma$) is applied per head to queries and keys:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

#### Sliding-window attention

Local and global layers alternate 3:1: 3 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 2{,}048
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 6{,}656$, $d_{ff} = 19{,}968$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{FFN}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **39 sliding-window + 13 global gated GQA**. With a 3:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 4 = 0$, and the sliding-window attention otherwise.

$$
h^{(52)} = \big(\mathrm{Block}_{52} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 26,624 cached values over all layers, 52 KiB in bf16.

This estimate assumes all 52 layers retain the full sequence. With a rolling cache, 39 layers keep only the last 2,048 tokens each.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)
- [Technical report](https://research.meta.ai/static/muse-glimmer-1-5-evaluation-methodology)
- [Model license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE)
- [Estimate memory for Muse Glimmer 1.5 30B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=muse-glimmer-1-5-30b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html#measured-ram-and-speed)

---
Source: [Muse Glimmer 1.5 (30B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/muse-glimmer-1-5-30b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
