# GigaChat 4 (708B-A41B)

**Sber** · Released 2026-11-26 · #134 of 152 (oldest → newest)

> GigaChat 4 uses Gated DeltaNet in three of every four decoder layers. The fourth uses gated multi-head latent attention with a sparse indexer that selects up to 2,048 earlier tokens per query.

[![GigaChat 4 (708B-A41B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gigachat-4-708b-a41b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/gigachat-4-708b-a41b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 708B total, 41B active (5.8% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 128,256 |
| License | MIT License |
| Model release date | 2026-11-26 |
| Decoder type | Sparse hybrid |
| Attention | Gated DeltaNet and gated MLA with DeepSeek Sparse Attention |
| Layer mix | 48 Gated DeltaNet + 16 gated MLA/DSA, plus 1 recurrent MTP layer |
| KV cache / token (bf16) | 22 KiB · Very low |
| Key detail | The first three feed-forward layers are dense. Each of the remaining 61 layers activates 8 of 256 routed experts and one shared expert per token. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 15.35T-token corpus, 20T-token pretraining target Sber sampled web text, code, and other sources at different rates. The same high-quality documents could appear more than once. ([GigaChat 4 technical report, section 2.1](https://giga.chat/blog/en/posts/gigachat-4-tech-report)) |
| Post-training methods | SFT, RL, Distillation After supervised fine-tuning, Sber trained specialist models with reinforcement learning. A single student learned from those specialists through on-policy distillation. ([Model card, training and alignment](https://huggingface.co/ai-sage/GigaChat4-708B-A41B#training-and-alignment)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 7,168 |
| $L$ (decoder layers) | 64 |
| $n_h$ (query heads) | 64 |
| $d_{ff}$ (dense FFN width) | 18,432 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,048 |
| Dense-FFN layers before MoE | 3 |
| $\lvert V\rvert$ (vocabulary) | 128,256 |
| Context | 1M (YaRN from a 32k base) |
| KV cache per token | 11,264 values over all layers (22 KiB in bf16) |

From the architecture diagram:

- 3 Gated DeltaNet layers then 1 gated MLA + DSA layer, repeated 16 times (48 + 16 layers); DSA selects up to 2,048 tokens per query; 64 MLA heads; partial RoPE in MLA layers
- Every norm is a GatedNorm: pre- and post-norm around each sublayer (sandwich) and a final GatedNorm
- First 3 layers dense SwiGLU (width 18,432); the rest MoE with 8 of 256 routed experts (width 2,048) plus 1 shared; 41B of 708B active (5.8%)
- One recurrent MTP layer

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 128,256 and $d_{\text{model}} = 7{,}168$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

Every norm in this model is a GatedNorm: the RMSNorm output is scaled by a sigmoid gate computed from the same input.

$$
\mathrm{GatedNorm}(x) = \mathrm{RMSNorm}(x) \odot \sigma(x\, W_g)
$$

### 3. Token mixers

GigaChat 4 (708B-A41B) interleaves softmax attention with linear-time mixers: *Gated DeltaNet and gated MLA with DeepSeek Sparse Attention*.

#### Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: $n_h = 64$ heads.

$$
c^{KV}_t = \bar h_t W^{DKV} \in \mathbb{R}^{d_c},\qquad k^{C}_{t,i} = c^{KV}_t W^{UK}_i,\qquad v_{t,i} = c^{KV}_t W^{UV}_i
$$

$$
c^{Q}_t = \bar h_t W^{DQ},\qquad q_{t,i} = \big[\,c^{Q}_t W^{UQ}_i\;;\;\mathrm{RoPE}(c^{Q}_t W^{QR}_i)\,\big],\qquad k_{t,i} = \big[\,k^{C}_{t,i}\;;\;\mathrm{RoPE}(\bar h_t W^{KR})\,\big]
$$

$$
o_{t,i} = \sum_{s \le t} \mathrm{softmax}_s\!\Big(\frac{q_{t,i}^{\top} k_{s,i}}{\sqrt{d_h + d_R}}\Big) v_{s,i},\qquad \text{KV cache per token per layer} = d_c + d_R
$$

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k = 2{,}048$ best-scoring positions:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 7{,}168$, $d_{ff} = 18{,}432$. It is used in the first 3 layers, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first 3 layers keep a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{GatedNorm}\big(\mathrm{Mix}(\mathrm{GatedNorm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{GatedNorm}\big(\mathrm{MoE}(\mathrm{GatedNorm}(u^{(\ell)}))\big)
$$

### 6. Layer stack

Layer mix: **48 Gated DeltaNet + 16 gated MLA/DSA, plus 1 recurrent MTP layer**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the linear-time mixer otherwise.

$$
h^{(64)} = \big(\mathrm{Block}_{64} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 11,264 cached values over all layers, 22 KiB in bf16.

Each of the 16 MLA layers stores a 512-element latent, 64 rotary key elements, and a 128-element indexer key per token. The estimate excludes the fixed DeltaNet state and the drafter. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{GatedNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(k)}_t = \mathrm{Block}_k\big(W_k[\mathrm{RMSNorm}(h'^{(k-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+k}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{(k)}_{\text{MTP}}
$$

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/ai-sage/GigaChat4-708B-A41B/blob/main/config.json)
- [Technical report](https://giga.chat/blog/en/posts/gigachat-4-tech-report)
- [Model license](https://huggingface.co/ai-sage/GigaChat4-708B-A41B/blob/main/LICENSE.txt)
- [Estimate memory for GigaChat 4 708B-A41B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=gigachat-4-708b-a41b)

---
Source: [GigaChat 4 (708B-A41B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/gigachat-4-708b-a41b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
