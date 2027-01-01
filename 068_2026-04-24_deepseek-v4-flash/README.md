# DeepSeek V4-Flash (284B)

**DeepSeek** · Released 2026-04-24 · #68 of 152 (oldest → newest)

> DeepSeek's efficient V4 preview keeps the million-token architecture while reducing the MoE scale to 284B parameters and 13B active parameters.

[![DeepSeek V4-Flash (284B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 284B total, 13B active (4.6% active) |
| Context (tokens) | 1,048,576 |
| License | MIT License |
| Model release date | 2026-04-24 |
| Decoder type | Sparse MoE |
| Attention | MLA-style CSA/HCA with mHC |
| Layer mix | 2 SWA-only + 21 CSA + 20 HCA |
| KV cache / token (bf16) | 6.71875 KiB (growing global cache only) · Very low |
| Key detail | Uses 256 experts, 6 routed plus 1 shared expert per token, hash-based routing, compressed attention, and the V4 MTP path. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 32T tokens Includes staged context extension to 1M tokens. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| Post-training methods | SFT, RLVR, RL, Distillation Domain experts receive SFT and GRPO, using verifiers and generative rewards, then are combined through on-policy distillation. ([DeepSeek V4 report](https://arxiv.org/html/2606.19348)) |
| AA Intelligence Index v5.0.2 | Total score N/A Knowledge Work 17.9 Coding N/A Science N/A General N/A |
| AA Intelligence Index v4.3.2 | Total score 34.3 General 31.8 Scientific 27.6 Coding 31.2 Agents 43.5 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 4,096 |
| $L$ (decoder layers) | 43 |
| $n_h$ (query heads) | 64 |
| Experts per MoE layer | 6 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,048 |
| $\lvert V\rvert$ (vocabulary) | 129k |
| Context | 1M (YaRN), 64k RoPE base |
| KV cache per token | 3,440 values over all layers (6.71875 KiB in bf16) |

From the architecture diagram:

- Attention: Compressed Sparse Attention (CSA) interleaved with Heavily Compressed Attention (HCA), partial RoPE; the first 2 layers use sliding-window attention alone
- mHC with 4 parallel residual streams: mHC pre (4 to 1) feeds each sublayer, mHC post + residual writes back, mHC res mixes streams; an mHC head (4 to 1) precedes the final RMSNorm
- First 3 blocks use hash-based MoE instead of learned top-k routing
- 1 shared + 6 of 256 routed experts per token, about 13B of 284B active

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 129k and $d_{\text{model}} = 4{,}096$.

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

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$. The first 3 MoE layers use hash-based routing, where $\mathcal{T}$ is a fixed function of the token id.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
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

Layer mix: **2 SWA-only + 21 CSA + 20 HCA**.

$$
h^{(43)} = \big(\mathrm{Block}_{43} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 3,440 cached values over all layers, 6.71875 KiB in bf16.

The per-token figure averages CSA/HCA global entries and the indexer keys in CSA layers. Total cache memory also depends on local windows and unfinished compression groups. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [CSA/HCA](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Architecture source](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures#%C2%A75-csahca-mhc-and-compressed-attention-caches-deepseek-v4)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2606.19348)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/LICENSE)
- [Estimate memory for DeepSeek V4-Flash](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-flash)

---
Source: [DeepSeek V4-Flash (284B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
