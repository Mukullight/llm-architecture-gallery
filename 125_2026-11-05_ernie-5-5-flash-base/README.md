# ERNIE 5.5 Flash Base (280B)

**Baidu** · Released 2026-11-05 · #125 of 152 (oldest → newest)

> Text-only base model with 37 heavily compressed attention layers and 6 MLA/DSA layers. Pretrained with up to 128K tokens of context; fine-tuning and inference support 1M tokens.

[![ERNIE 5.5 Flash Base (280B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ernie-5-5-flash-base.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ernie-5-5-flash-base.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 280B total, 14B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 201,216 (~201k) |
| License | ERNIE 5.5 Flash Base Model License Agreement v1.0 |
| Model release date | 2026-11-05 |
| Decoder type | Sparse MoE |
| Attention | Gated HCA and MLA with DeepSeek Sparse Attention, VHA, and QK-Norm |
| Layer mix | 37 HCA + 6 MLA/DSA; 1 dense FFN + 42 latent MoE |
| KV cache / token (bf16) | 8.5390625 KiB (growing global cache only) · Very low |
| Key detail | Four-stream mHC surrounds attention and latent MoE. Two sigmoid routers select 10 of 512 routed experts, alongside one always-active shared expert. ECHO reuses the final backbone layer for multi-token prediction. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 33.5T tokens Text-only pretraining from scratch. ([ERNIE 5.5 Flash Base model card](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base)) |
| Post-training methods | None (base model) Released at the end of pretraining, before any mid-training or post-training. ([ERNIE 5.5 Flash Base model card](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 43 |
| $n_h$ (query heads) | 64 |
| Experts per MoE layer | 10 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,048 |
| $d_{\ell}$ (latent expert width) | 2,048 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 201,216 |
| Context | 128k training, 1M with YaRN |
| KV cache per token | 4,372 values over all layers (8.53906 KiB in bf16) |

From the architecture diagram:

- 37 HCA layers (128x compression, 512-d heads) and 6 MLA/DSA layers (256-d heads, top-2,048); 64 heads; gated attention, QK-Norm, Virtual Head Attention (low-rank gates mixing heads)
- mHC with 4 streams: mHC pre (4 to 1) before each sublayer, mHC post + residual after, mHC res mixing streams; 4-to-1 mHC head before the final norm
- Layer 1 dense FFN; layers 2-43 Latent MoE: two sigmoid routers jointly pick 10 of 512 experts, input down-projected 4,096 to 2,048, RMSNorm + up-projection back; 1 full-width shared expert; experts use SiTU-GLU
- MultiMax output; ECHO multi-token prediction reuses the last backbone layer; 14B of 280B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 201,216 and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MLA (multi-head latent attention)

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

#### Compressed attention (CSA / HCA)

Keys and values of each block of $m$ tokens are pooled into one compressed entry. Queries attend to the compressed past plus an uncompressed sliding window:

$$
\tilde k_j = \sum_{s \in \text{block } j} \alpha_s\, k_s,\quad \tilde v_j = \sum_{s \in \text{block } j} \alpha_s\, v_s,\qquad o_t = \mathrm{Attn}\big(q_t,\; \{\tilde k_j,\tilde v_j\}_{j} \cup \{k_s, v_s\}_{t-w<s\le t}\big)
$$

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $10$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 2{,}048$ (from $d_{\text{model}} = 4{,}096$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 4$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

Before the final norm an mHC head mixes the 4 streams back into one (4 to 1).

### 6. Layer stack

Layer mix: **37 HCA + 6 MLA/DSA; 1 dense FFN + 42 latent MoE**.

$$
h^{(43)} = \big(\mathrm{Block}_{43} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 4,372 cached values over all layers, 8.53906 KiB in bf16.

The per-token estimate includes amortized 128×-compressed HCA caches, MLA latent and rotary keys, and DSA indexer keys in bf16. It excludes bounded local and compressor state and ECHO draft caches, so no total cache estimate is shown. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://ernie.baidu.com/release/ernie-5-5-flash-base/)
- [Model configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/blob/main/config.json)
- [Model license](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/blob/main/LICENSE)
- [Estimate memory for ERNIE 5.5 Flash Base](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ernie-5-5-flash-base)

---
Source: [ERNIE 5.5 Flash Base (280B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ernie-5-5-flash-base/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
