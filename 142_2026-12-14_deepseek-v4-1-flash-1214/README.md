# DeepSeek-V4.1-Flash-1214 (552B)

**DeepSeek** · Released 2026-12-14 · #142 of 152 (oldest → newest)

> The December 14 checkpoint uses a 20-layer causal encoder and a 20-layer decoder with CSA2 cache sharing and Engram memory. The figure shows the text backbone.

[![DeepSeek-V4.1-Flash-1214 (552B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash-1214.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 129,280 |
| License | MIT License |
| Model release date | 2026-12-14 |
| Decoder type | Sparse MoE (causal encoder-decoder) |
| Attention | MLA-style CSA2 + SWA with cross-layer KV and sparse-index reuse |
| Layer mix | 20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA |
| KV cache / token (bf16) | 3.125 KiB (growing global cache only) · Very low |
| Key detail | Decoder global KV comes from final encoder states. Single-Pass mHC mixes four residual streams around each attention and MoE sublayer. The three draft layers implement DSpark. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 45T tokens (original model) DeepSeek trained the original Flash model on text and images. The 1214 release notes do not give an additional token count. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| Post-training methods | Not disclosed DeepSeek used SFT, RL, and on-policy distillation for the original Flash model. The 1214 release notes do not specify how the post-training recipe changed. ([DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Original DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)) |
| AA Intelligence Index v5.1 | Total score 37.7 Knowledge Work 56.9 Coding 38.3 Science 19.5 General 35.9 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 5,120 |
| $L$ (decoder layers) | 40 |
| Experts per MoE layer | 6 of 384 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 2,304 |
| $\lvert V\rvert$ (vocabulary) | 129k |
| Context | 64k pretraining, 1M with YaRN |
| KV cache per token | 1,600 values over all layers (3.125 KiB in bf16) |

From the architecture diagram:

- Causal encoder (20 layers: 2 x SWA+MoE, 3 x [CSA2(2,Full)+MoE then 5 x CSA2(2,Reuse)+MoE]) feeding a decoder (20 layers) that reads a shared CED global KV
- CSA2(ratio, mode): Full builds global KV and sparse indices, Reindex recomputes indices from a hierarchical-indexer candidate pool, Reuse shares both; CSA2 includes SWA
- Single-pass mHC with 4 residual streams around every attention and MoE sublayer; each sublayer computes the pre-mix weights for the next; final 4-to-1 pre-mix before the last RMSNorm
- Engram: 196B of n-gram lookup tables in encoder blocks 2 and 15; MoE with 6 of 384 routed experts (width 2,304) plus 1 shared; 8B active for prefill, 16B for decoding

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 129k and $d_{\text{model}} = 5{,}120$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h_t \leftarrow h_t + \sum_{j=1}^{H} E_j\big[\mathrm{hash}_j(x_{t-n+1},\dots,x_t)\big]
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Attention: MLA (multi-head latent attention)

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key).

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

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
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

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

#### Cross-layer KV sharing

Later layers do not compute their own K/V. They read the cache of an earlier layer $\ell' < \ell$:

$$
K^{(\ell)}, V^{(\ell)} := K^{(\ell')}, V^{(\ell')}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $384$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $6$. A shared expert always runs. Each routed expert has width $d_{ff}^{(e)} = 2{,}304$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{384},\, 6),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

Layer mix: **20 encoder + 20 decoder layers; 2 SWA-only + 38 CSA2/SWA**.

KV cache per token (from the gallery's memory calculator): 1,600 cached values over all layers, 3.125 KiB in bf16.

CSA2 shares global KV and indexer keys across layers while keeping per-layer sliding-window state. The per-token value describes growing global caches only; a total-cache estimate is not shown. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

This model splits its stack into a causal encoder and a decoder. The decoder's global attention reads K/V computed from the final encoder states.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [mHC](https://sebastianraschka.com/llm-architecture-gallery/mhc/) · [KV Sharing](https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Architecture source](https://sebastianraschka.com/blog/2026/kimi-k3-1-pro-vs-deepseek-v4-1-flash.html#deepseek-v4-1-flash-1214)
- [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
- [Technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [Model license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE)
- [Estimate memory for DeepSeek-V4.1-Flash-1214](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=deepseek-v4-1-flash-1214)

---
Source: [DeepSeek-V4.1-Flash-1214 (552B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash-1214/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
