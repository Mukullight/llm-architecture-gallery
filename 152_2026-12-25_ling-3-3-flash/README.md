# Ling 3.3 Flash (560B)

**InclusionAI** · Released 2026-12-25 · #152 of 152 (oldest → newest)

> Ling-3.3-flash accepts text, images, and video. The figure shows the text decoder, where every eighth layer uses compressed sparse attention (CSA).

[![Ling 3.3 Flash (560B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-3-flash.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-3-3-flash.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 560B total, 25B active (4.5% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 157,184 (~157k) |
| License | MIT License |
| Model release date | 2026-12-25 |
| Decoder type | Sparse hybrid |
| Attention | 7:1 Kimi Delta Attention and compressed sparse attention (gated MLA) |
| Layer mix | 63 Kimi Delta Attention (KDA) + 9 compressed sparse attention (CSA) |
| KV cache / token (bf16) | 10.6875 KiB (MLA latents, rotary keys, and pooled indexer keys) · Very low |
| Key detail | What gets compressed here? The indexer uses one key per four tokens to select up to 512 blocks. MLA still attends to the individual tokens in the selected blocks, plus the tokens seen so far in the current block. |
| Implementation note | The first 4 layers use dense feedforward networks. In each of the remaining 68 layers, the router selects 8 of 512 experts per token. One additional shared expert processes every token. ([Ling 3.3 Flash decoder](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/modeling_bailing_moe_v3_3.py#L1559)) |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | >10T text tokens (training corpus) InclusionAI reports the size of the text corpus after preprocessing. The number of tokens seen during pretraining is undisclosed. ([Training data summary, section 1.3](https://huggingface.co/inclusionAI/AI-Transparency/resolve/main/Ling-3.3-flash_TDS-Summary.pdf)) |
| Post-training methods | Not disclosed InclusionAI used Ling 3.0 models to generate examples for tasks such as coding and instruction following. The authors don’t specify which post-training methods they used for Ling 3.3 Flash. ([Training data summary, section 2.5](https://huggingface.co/inclusionAI/AI-Transparency/resolve/main/Ling-3.3-flash_TDS-Summary.pdf), [Model card](https://huggingface.co/inclusionAI/Ling-3.3-flash)) |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

| Quantity | Value |
|---|---|
| $L$ (decoder layers) | 72 |
| Experts per MoE layer | 8 of 512 routed + 1 shared |
| Dense-FFN layers before MoE | 4 |
| Context | 1M |
| KV cache per token | 5,472 values over all layers (10.6875 KiB in bf16) |

From the architecture diagram:

- 7:1 pattern: layers 1-7 Kimi Delta Attention, layer 8 compressed sparse attention (gated MLA), repeated 9 times
- CSA: keys grouped into 4-token blocks, a 32-head indexer picks the top 512 blocks, MLA runs over the selected tokens; RMSNorm on Q and KV latents; sigmoid output gate; partial RoPE only in CSA layers
- KDA: Conv+SiLU on Q/K/V, L2-normalized Q/K, alpha/beta gates, RMSNorm and sigmoid output gate
- First 4 layers dense FFNs, the rest MoE (Ling-3.x flash: 8 of 512 routed experts plus 1 shared); text decoder only

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

### 3. Token mixers

Ling 3.3 Flash (560B) interleaves softmax attention with linear-time mixers: *7:1 Kimi Delta Attention and compressed sparse attention (gated MLA)*.

#### Attention: MLA (multi-head latent attention)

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

#### Token mixer: Kimi Delta Attention (KDA)

KDA is Gated DeltaNet with a channel-wise decay: a diagonal gate $\mathrm{Diag}(\alpha_t)$ lets each key channel forget at its own rate:

$$
S_t = \big(I - \beta_t\, k_t k_t^{\top}\big)\,\mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^{\top},\qquad o_t = S_t^{\top} q_t
$$

#### Gated short convolution

A cheap local mixer: a depthwise causal convolution over the last $k$ tokens, gated on both sides:

$$
(B_t, C_t, \tilde x_t) = \bar h_t W^{\text{in}},\qquad y_t = C_t \odot \sum_{j=0}^{k-1} w_j \odot \big(B_{t-j} \odot \tilde x_{t-j}\big),\qquad \mathrm{out}_t = y_t W^{\text{out}}
$$

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first 4 layers keep a dense FFN.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

### 6. Layer stack

Layer mix: **63 Kimi Delta Attention (KDA) + 9 compressed sparse attention (CSA)**. With a 7:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 8 = 0$, and the linear-time mixer otherwise.

$$
h^{(72)} = \big(\mathrm{Block}_{72} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

KV cache per token (from the gallery's memory calculator): 5,472 cached values over all layers, 10.6875 KiB in bf16.

Each of the 9 CSA layers stores a 512-element MLA latent and a 64-element rotary key per token, plus one 128-element indexer key per four tokens. This estimate assumes pooled keys and omits the unfinished block. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [ShortConv](https://sebastianraschka.com/llm-architecture-gallery/shortconv/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/config.json)
- [Model license](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/README.md)
- [Estimate memory for Ling 3.3 Flash](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-3-3-flash)

---
Source: [Ling 3.3 Flash (560B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-3-3-flash/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
