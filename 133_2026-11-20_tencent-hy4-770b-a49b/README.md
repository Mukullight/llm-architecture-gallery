# Tencent Hy4 (770B-A49B)

**Tencent** · Released 2026-11-20 · #133 of 152 (oldest → newest)

> Tencent Hy4 770B-A49B combines gated DeepSeek Sparse Attention with four-stream identity Hyper-Connections (iHC). After one dense layer, each of the next 77 layers activates 8 of 256 routed experts and one shared expert per token.

[![Tencent Hy4 (770B-A49B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-770b-a49b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-770b-a49b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 770B backbone, 49B active (6.4% active), plus a 3.3B DFly2 drafter |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 (~121k) |
| License | Tencent Hy License 1.0 |
| Model release date | 2026-11-20 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with DeepSeek Sparse Attention and cross-layer index reuse (IndexCache) |
| Layer mix | 78 gated MLA/DSA layers (1 dense FFN + 77 MoE) |
| KV cache / token (bf16) | 93 KiB · Moderate |
| Key detail | The five-layer DFly2 drafter reuses both the backbone's KV cache and the token positions selected by its top-2,048 sparse attention indexer. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Tencent reports using synthetic instruction data during mid-training. The model card gives no total token count. ([Model card](https://huggingface.co/tencent/Hy4#pretrained-model-capability)) |
| Post-training methods | RL The team used reinforcement learning for reasoning and long-horizon agent tasks. ([Core contributor's description of Hy4 post-training](https://xxzcc.github.io/), [Model card](https://huggingface.co/tencent/Hy4#key-improvements)) |
| AA Intelligence Index v5.1 | Total score 32.2 Knowledge Work 50.1 Coding 33.9 Science 9.5 General 35.3 |
| AA Intelligence Index v5.0.2 | Total score 34.6 Knowledge Work 45.8 Coding 33.9 Science 23.3 General 35.3 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 6,144 |
| $L$ (decoder layers) | 78 |
| $n_h$ (query heads) | 64 |
| $d_{ff}$ (dense FFN width) | 18,432 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 121k |
| Context | 1M |
| KV cache per token | 47,616 values over all layers (93 KiB in bf16) |

From the architecture diagram:

- Gated MLA with DeepSeek Sparse Attention: 64 attention heads, 32 indexer heads, top-k 2,048; partial RoPE (RoPE + NoPE dims)
- iHC (identity hyper-connections) with 4 residual branches: iHC Read (RMSNorm the 4-stream state, one scalar gate per stream, gated sum) and iHC Write R_i <- R_i + s_i y; final iHC head
- Layer 1 dense FFN (width 18,432); the other 77 use MoE with 8 of 256 routed experts plus 1 shared; 49B of 770B active
- 5-layer DFly2 drafter (3.3B) for speculative decoding

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 121k and $d_{\text{model}} = 6{,}144$.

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

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k = 2{,}048$ best-scoring positions, with $H_I = 32$ indexer heads:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 6{,}144$, $d_{ff} = 18{,}432$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first layer keeps a dense FFN.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### Identity hyper-connections (iHC)

The residual stream is kept as $n = 4$ parallel branches $R_1..R_4$. iHC Read RMSNorms the 4-branch state and collapses it with one scalar gate per branch. iHC Write adds the sublayer output to every branch with its own scalar gate. Unlike mHC there is no branch-mixing matrix $\mathcal{H}^{\text{res}}$:

$$
x^{\text{in}} = \sum_{i=1}^{4} \sigma(a_i)\, \mathrm{RMSNorm}(R)_i,\qquad R_i \leftarrow R_i + s_i\, F(x^{\text{in}}),\quad i = 1..4
$$

### 6. Layer stack

Layer mix: **78 gated MLA/DSA layers (1 dense FFN + 77 MoE)**.

$$
h^{(78)} = \big(\mathrm{Block}_{78} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 47,616 cached values over all layers, 93 KiB in bf16.

All 78 layers store the MLA latent and rotary key. IndexCache stores independent indexer keys in 21 layers. DFly2 reuses the backbone's cache and sparse indices. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4 770B-A49B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-770b-a49b)

---
Source: [Tencent Hy4 (770B-A49B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-770b-a49b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
