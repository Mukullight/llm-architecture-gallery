# Tencent Hy4.1-flash (220B-A12B)

**Tencent** · Released 2026-12-24 · #151 of 152 (oldest → newest)

> Hy4.1 Flash uses the same 42-layer text decoder and vision encoder as Hy4-flash. For speculative decoding, Tencent replaced DFly2 with DFly2.1.

[![Tencent Hy4.1-flash (220B-A12B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-1-flash-220b-a12b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/tencent-hy4-1-flash-220b-a12b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 120,832 |
| License | Tencent Hy License 1.0 |
| Model release date | 2026-12-24 |
| Decoder type | Sparse MoE |
| Attention | Gated MLA with 512-token sliding windows and IndexPool, a variant of DeepSeek Sparse Attention |
| Layer mix | 2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA) |
| KV cache / token (bf16) | 14.25 KiB (growing global cache only) · Very low |
| Key detail | The first layer has a dense feedforward network. In each of the next 41 layers, the router selects 16 of 512 experts per token. The routed experts work on a 1,536-dimensional projection, while the shared expert receives the full 3,072-dimensional input. |
| Implementation note | Tencent increased the draft block size from 6 to 8. The five layers of DFly2.1 reuse the KV cache and sparse attention indices from layers 26, 30, 34, 38, and 42 of the text decoder. ([DFly2.1 for speculative decoding](https://huggingface.co/tencent/Hy4.1-flash#dfly21-for-speculative-decoding)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Tencent reports using synthetic instruction examples during mid-training. The model card gives no pretraining token count. ([Model card, pretrained model capability](https://huggingface.co/tencent/Hy4.1-flash#pretrained-model-capability)) |
| Post-training methods | RL Tencent used its WorkBuddy environment for reinforcement learning on tasks such as editing slides and working with spreadsheets. ([Model card, key improvements](https://huggingface.co/tencent/Hy4.1-flash#key-improvements)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 42 |
| MLA query rank $d_c'$ | 1,024 |
| MLA KV rank $d_c$ | 512 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 13,824 |
| Experts per MoE layer | 16 of 512 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 1,536 |
| $d_{\ell}$ (latent expert width) | 1,536 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 121k |
| Context | 1M |
| KV cache per token | 7,296 values over all layers (14.25 KiB in bf16) |

From the architecture diagram:

- Hybrid gated MLA with sinks (Q rank 1,024, KV rank 512): 12 sparse layers (32 heads, 4x IndexPool, 16 index heads, top-2,048) and 30 SWA layers (64 heads, window 512); order 2 x Sparse + 10 x (3 x SWA + Sparse); partial MRoPE on 64 of 256 dims
- iHC with 4 residual branches: iHC Read (RMSNorm the 4-stream state, scalar gate per stream, gated sum), iHC Write R_i <- R_i + s_i y; final iHC head
- Sandwich norm (pre- and post-RMSNorm) around both sublayers
- Engram (63.5B): bigram/trigram lookup with 8 hash heads x 96 dims at layers 2, 12, 22, 32
- Layer 1 dense FFN (13,824); layers 2-42 LatentMoE: sigmoid router on the full input picks 16 of 512 experts, input down-projected 3,072 to 1,536, SwiGLU with clip limit 10, weighted sum up-projected back, plus 1 shared expert (1,536) and a post-RMSNorm

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 121k and $d_{\text{model}} = 3{,}072$.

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

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: KV latent $d_c = 512$, query latent $d_c' = 1{,}024$.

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
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

#### Attention sinks

A learned per-head logit $s_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{s_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 13{,}824$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $16$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 1{,}536$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 1{,}536$ (from $d_{\text{model}} = 3{,}072$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 16),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

### Identity hyper-connections (iHC)

The residual stream is kept as $n = 4$ parallel branches $R_1..R_4$. iHC Read RMSNorms the 4-branch state and collapses it with one scalar gate per branch. iHC Write adds the sublayer output to every branch with its own scalar gate. Unlike mHC there is no branch-mixing matrix $\mathcal{H}^{\text{res}}$:

$$
x^{\text{in}} = \sum_{i=1}^{4} \sigma(a_i)\, \mathrm{RMSNorm}(R)_i,\qquad R_i \leftarrow R_i + s_i\, F(x^{\text{in}}),\quad i = 1..4
$$

### 6. Layer stack

Layer mix: **2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA)**.

KV cache per token (from the gallery's memory calculator): 7,296 cached values over all layers, 14.25 KiB in bf16.

Each layer stores a 512-element MLA latent and a 64-element rotary key per retained token. The 12 global layers also store one 128-element indexer key per four tokens. The 30 sliding-window layers each retain up to 512 tokens. DFly2.1 reuses the backbone's cache. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4.1-flash/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4.1-flash 220B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-1-flash-220b-a12b)

---
Source: [Tencent Hy4.1-flash (220B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-1-flash-220b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
