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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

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

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>201,216 × 4,096"]
  subgraph BLK["Decoder block × 43"]
    direction TB
    R1["mHC pre<br/>4 streams → 1"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1["Gated MLA (latent attention)<br/>64 heads<br/>QK-Norm, partial RoPE, sparse (indexer top-k), compressed KV"]
    N1 --> M1
    A1(["mHC post<br/>+ residual"])
    M1 --> A1
    R2["mHC pre<br/>4 streams → 1"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["LatentMoE (SwiGLU experts)<br/>10 of 512 routed + 1 shared<br/>expert width 2,048<br/>latent width 2,048<br/>layer 1: dense FFN"]
    N2 --> F1
    A2(["mHC post<br/>+ residual"])
    F1 --> A2
    A1 --> R2
    A1 -. residual .-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> HD["mHC head (4 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 201,216 logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 201,216 and $d_{\text{model}} = 4{,}096$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $|V|$: vocabulary size

**Why this design:** A lookup table is the cheapest way to turn a discrete id into a vector the network can add and multiply. Everything downstream only ever sees these vectors, so the embedding width sets the size of every later layer.

### 2. Normalization: RMSNorm

RMSNorm drops the mean subtraction and the bias. It rescales each token vector by its root mean square:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}
$$

where

- $\mathrm{RMSNorm}$: root-mean-square normalization (section 2)
- $x$: input vector of the function (a token's hidden state)
- $\gamma$: learned per-channel gain (scale) of the norm
- $\odot$: element-wise (Hadamard) product
- $d$: width of the vector being normalized or mixed (here $d_{\text{model}}$)
- $i$: index: attention head, vector component or residual branch, depending on the equation
- $x_i$: the $i$-th component of $x$
- $\varepsilon$: small constant that avoids division by zero

**Why this design:** RMSNorm keeps only the rescaling part of LayerNorm. It costs less, has no bias, and in practice trains as stably, which is why nearly every modern decoder uses it.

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

where

- $c^{KV}_t$: compressed key/value latent of token $t$: the only per-token entry cached
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^{DKV}$: down-projection from the hidden state to the KV latent
- $d_c$: width of the compressed latent
- $t$: position of the current token (the query position)
- $k^{C}_{t,i}$: content (position-free) part of head $i$'s key
- $W^{UK}_i, W^{UV}_i$: up-projections from the latent to head $i$'s key and value
- $q_{t,i}, k_{t,i}, v_{t,i}, o_{t,i}$: query, key, value and output of head $i$ at position $t$
- $c^{Q}_t$: compressed query latent
- $W^{DQ}$: down-projection to the query latent
- $W^{UQ}_i$: up-projection from the query latent to head $i$'s query
- $\mathrm{RoPE}$: rotary position embedding (rotates channel pairs by a position-dependent angle)
- $W^{QR}_i, W^{KR}$: projections producing the narrow query/key parts that carry RoPE
- $s$: position of an earlier token (a key position), $s \le t$
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- ${}^{\top}$: transpose
- $d_h$: width of one attention head
- $d_R$: width of the decoupled RoPE key

**Why this design:** Caching one small latent per token instead of full keys and values cuts memory by an order of magnitude. The up-projections recreate per-head keys and values on the fly, and the separate RoPE key keeps position information out of the compressed part.

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

where

- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $\theta_j$: rotation frequency of channel pair $j$
- $b$: RoPE base (sets the range of rotation frequencies)

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### QK-Norm

RMSNorm is applied per head to queries and keys before RoPE. This bounds the attention logits and stabilizes training:

$$
q \leftarrow \mathrm{RMSNorm}(q),\qquad k \leftarrow \mathrm{RMSNorm}(k)
$$

where

- $q$: query vector of one head
- $\leftarrow$: is replaced by (an in-place update)
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

where

- $\tilde O_i$: head output after the sigmoid gate
- $O_i$: output of head $i$: attention-weighted sum of values
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W^{G}_i$: gate projection of head $i$
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

#### Compressed attention (CSA / HCA)

Keys and values of each block of $m$ tokens are pooled into one compressed entry. Queries attend to the compressed past plus an uncompressed sliding window:

$$
\tilde k_j = \sum_{s \in \text{block } j} \alpha_s\, k_s,\quad \tilde v_j = \sum_{s \in \text{block } j} \alpha_s\, v_s,\qquad o_t = \mathrm{Attn}\big(q_t,\; \{\tilde k_j,\tilde v_j\}_{j} \cup \{k_s, v_s\}_{t-w<s\le t}\big)
$$

where

- $\tilde k_j, \tilde v_j$: compressed key and value of block $j$
- $\alpha_s$: learned pooling weights inside a block
- $o_t$: attention (or memory read-out) output of token $t$
- $q_t$: query of token $t$ (what to read from the state)
- $w$: sliding-window size in tokens

**Why this design:** Pooling blocks of tokens into single entries makes the distant past cheap to attend to, while the uncompressed window keeps full detail for nearby tokens.

#### Sparse attention (indexer + top-k)

A lightweight indexer scores every past token. Full attention then runs only over the $k$ best-scoring positions (typically 2,048):

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}\,\mathrm{ReLU}\big(q^{I}_{t,j}\cdot k^{I}_{s}\big),\qquad \mathcal{S}_t = \mathrm{TopK}_s(I_{t,s}),\qquad o_t = \sum_{s \in \mathcal{S}_t} \mathrm{softmax}_s(S_{ts})\, v_s
$$

where

- $I_{t,s}$: indexer score: how relevant key $s$ looks to query $t$
- $H_I$: number of indexer heads
- $w_{t,j}$: weight of indexer head $j$ for query $t$
- $\mathrm{ReLU}$: rectified linear unit, $\max(0,\cdot)$
- $I$: identity matrix
- $q^{I}_{t,j}, k^{I}_{s}$: small indexer query and key
- $\mathcal{S}_t$: set of key positions selected for query $t$
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $S_i$: attention scores (logits) of head $i$, one per query-key pair

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

### 4b. Mixture of experts

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $10$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 2{,}048$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 2{,}048$ (from $d_{\text{model}} = 4{,}096$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 10),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \Big(\sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x W_{\downarrow})\Big) W_{\uparrow} + \mathrm{FFN}_{\text{shared}}(x),\qquad W_{\downarrow} \in \mathbb{R}^{d_{\text{model}}\times d_{\ell}}
$$

where

- $s_j$: router score of expert $j$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $W_{\downarrow}, W_{\uparrow}$: down- and up-projection around the latent experts
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token
- $d_{\ell}$: latent width the routed experts run in
- $\ell$: layer index

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Manifold-constrained hyper-connections (mHC)

The residual stream widens to $n = 4$ parallel streams $H \in \mathbb{R}^{n\times d}$. Learned maps read from the streams, write to them, and mix them. The mixing matrix is kept doubly stochastic (Sinkhorn), so the signal norm stays stable:

$$
H^{(\ell)} = \mathcal{H}^{\text{res}}_\ell\, H^{(\ell-1)} + (\mathcal{H}^{\text{post}}_\ell)^{\top}\, F\big(\mathcal{H}^{\text{pre}}_\ell H^{(\ell-1)}\big),\qquad \mathcal{H}^{\text{res}}_\ell \in \text{Birkhoff polytope}
$$

where

- $H^{(\ell)}$: the $n$ parallel residual streams after layer $\ell$
- $\mathcal{H}^{\text{res}}_\ell$: stream-mixing matrix (doubly stochastic)
- $\mathcal{H}^{\text{pre}}_\ell, \mathcal{H}^{\text{post}}_\ell$: maps that read the sublayer input from the streams and write its output back
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

Before the final norm an mHC head mixes the 4 streams back into one (4 to 1).

**Why this design:** Widening the residual stream into several streams increases its capacity. Constraining the mixing matrix to be doubly stochastic stops the signal from growing or shrinking across many layers.

### 6. Layer stack

Layer mix: **37 HCA + 6 MLA/DSA; 1 dense FFN + 42 latent MoE**.

$$
h^{(43)} = \big(\mathrm{Block}_{43} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 4,372 cached values over all layers, 8.53906 KiB in bf16.

The per-token estimate includes amortized 128×-compressed HCA caches, MLA latent and rotary keys, and DSA indexer keys in bf16. It excludes bounded local and compressor state and ECHO draft caches, so no total cache estimate is shown. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

### 7. Unembedding and next-token probability

The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

$$
z = \mathrm{RMSNorm}\big(h^{(L)}_t\big)\, W_U \in \mathbb{R}^{|V|},\qquad P(x_{t+1} = v \mid x_{\le t}) = \frac{e^{z_v/\tau}}{\sum_{u} e^{z_u/\tau}}
$$

where

- $z$: vector of vocabulary logits
- $L$: number of decoder layers
- $W_U$: unembedding (output) matrix, $d_{\text{model}} \times |V|$
- $P(x_{t+1} = v)$: probability of the next token
- $v$: a vocabulary entry
- $u$: summation index over the vocabulary
- $e$: Euler's number (base of the natural exponential)
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

### Multi-token prediction (MTP)

Extra lightweight heads predict tokens further ahead. During training they add an auxiliary loss. At inference they draft tokens for speculative decoding:

$$
h'^{(\delta)}_t = \mathrm{Block}_\delta\big(W_\delta[\mathrm{RMSNorm}(h'^{(\delta-1)}_t);\, \mathrm{RMSNorm}(W_E[x_{t+\delta}])]\big),\qquad \mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda_{\text{MTP}}}{D_{\text{MTP}}}\sum_{\delta=1}^{D_{\text{MTP}}} \mathcal{L}^{(\delta)}_{\text{MTP}}
$$

where

- $h'^{(\delta)}_t$: hidden state of MTP depth $\delta$
- $\delta$: MTP depth: how many tokens ahead this module predicts
- $\mathrm{Block}_\delta$: the MTP module's transformer block
- $W_\delta$: projection merging the previous state with the next token's embedding
- $\mathcal{L}$: training loss
- $\mathcal{L}_{\text{main}}, \mathcal{L}^{(\delta)}_{\text{MTP}}$: next-token loss and the depth-$\delta$ MTP loss
- $\lambda_{\text{MTP}}$: weight of the MTP loss
- $D_{\text{MTP}}$: number of extra tokens predicted (MTP depth)

**Why this design:** Predicting several tokens ahead gives a denser training signal, and the extra heads can propose draft tokens that the main model verifies in one pass, which speeds up generation.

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
