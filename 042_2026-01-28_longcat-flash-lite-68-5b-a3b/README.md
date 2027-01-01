# LongCat-Flash-Lite (68.5B-A3B)

**Meituan** · Released 2026-01-28 · #42 of 152 (oldest → newest)

> Meituan's LongCat-Next text backbone is a lightweight MoE that shifts a large share of parameters into N-gram embeddings while keeping sparse inference around 3B active parameters.

[![LongCat-Flash-Lite (68.5B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-flash-lite-68-5b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/longcat-flash-lite-68-5b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 68.5B total, ~3B active avg (4.4% active) |
| Context (tokens) | 256,000 |
| Vocabulary | 131,072 |
| License | MIT License |
| Model release date | 2026-01-28 |
| Decoder type | Sparse MoE |
| Attention | MLA with RoPE + NoPE |
| Layer mix | 14 logical layers / 28 MLA sublayers |
| KV cache / token (bf16) | 31.5 KiB · Low |
| Key detail | Uses N-gram embedding expansion, Shortcut MoE routing over 256 routed plus 128 zero/identity experts, and top-k 12 expert choices per token. One MTP layer can draft tokens for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | 11T + 1.5T midtraining tokens 11T tokens of initial pretraining are followed by 1.5T tokens of midtraining and context extension, for 12.5T before SFT. ([Technical report](https://arxiv.org/html/2601.21204v1)) |
| Post-training methods | SFT The report states that the released chat model is supervised fine-tuned after pretraining and midtraining. ([Technical report](https://arxiv.org/html/2601.21204v1)) |
| AA Intelligence Index v4.3.2 | Total score 11.5 General N/A Scientific 2.9 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 3,072 |
| $L$ (decoder layers) | 14 |
| $n_h$ (query heads) | 32 |
| $d_{ff}$ (dense FFN width) | 6,144 |
| Experts per MoE layer | 12 of 256 routed |
| $d_{ff}^{(e)}$ (expert width) | 1,024 |
| $\lvert V\rvert$ (vocabulary) | 131k |
| Context | 256k (YaRN), 32k RoPE base |
| KV cache per token | 16,128 values over all layers (31.5 KiB in bf16) |

From the architecture diagram:

- Each of the 14 logical layers has 2 MLA sublayers and 2 dense FFNs (intermediate 6,144) in sequence, plus a shortcut MoE that reads the stream after the first attention and adds its output at the end of the layer
- MoE has 256 FFN experts plus 128 identity (zero-compute) experts; 12 are selected per token, so the active compute varies by token
- Token + n-gram embedding: the n-gram expansion holds 31.4B parameters (46% of the total)
- Partial RoPE in MLA, YaRN context 256k

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>131k × 3,072"]
  NG["N-gram / Engram lookup<br/>hashed recent tokens"] -.-> BLK
  subgraph BLK["Decoder block × 14"]
    direction TB
    N1["RMSNorm 1"]
    M1["MLA (latent attention)<br/>32 heads<br/>partial RoPE / NoPE"]
    N1 --> M1
    A1(("⊕"))
    M1 --> A1
    N2["RMSNorm 2"]
    F1["MoE (SwiGLU experts)<br/>12 of 256 routed<br/>expert width 1,024"]
    N2 --> F1
    A2(("⊕"))
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
    SC["Shortcut MoE"]
    A1 -.-> SC
    SC -.-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 131k logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 131k and $d_{\text{model}} = 3{,}072$.

$$
h^{(0)}_t = W_E[x_t] \in \mathbb{R}^{d_{\text{model}}}, \qquad W_E \in \mathbb{R}^{|V| \times d_{\text{model}}}
$$

$$
h_t \leftarrow h_t + \sum_{j=1}^{N_{\text{hash}}} E_j\big[\mathrm{hash}_j(x_{t-N+1},\dots,x_t)\big]
$$

where

- $h^{(\ell)}$: residual stream (hidden state) after layer $\ell$; $h^{(0)}$ is the embedding output
- $W_E$: token embedding matrix, one learned row per vocabulary entry
- $x_t$: id of the token at position $t$
- $\mathbb{R}$: real numbers; $\mathbb{R}^{a\times b}$ is a real $a\times b$ matrix
- $d_{\text{model}}$: model width: the length of every residual-stream vector
- $|V|$: vocabulary size
- $h_t$: hidden state of token $t$
- $\leftarrow$: is replaced by (an in-place update)
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $N_{\text{hash}}$: number of hash tables
- $E_j$: the $j$-th hashed n-gram embedding table
- $t$: position of the current token (the query position)
- $N$: n-gram order (how many recent tokens are hashed together)
- $\mathrm{hash}_j$: the $j$-th hash function, mapping the last $N$ token ids to a table row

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

MLA (multi-head latent attention) compresses keys and values into one small latent $c^{KV}_t$ and caches only that latent. A separate, narrow key carries RoPE (the decoupled RoPE key). In this model: $n_h = 32$ heads.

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

Where the model uses NoPE in MLA layers, the RoPE key part is dropped, so $k_{t,i} = k^{C}_{t,i}$.

**Why this design:** Caching one small latent per token instead of full keys and values cuts memory by an order of magnitude. The up-projections recreate per-head keys and values on the fly, and the separate RoPE key keeps position information out of the compressed part.

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

where

- $\theta_j$: rotation frequency of channel pair $j$
- $b$: RoPE base (sets the range of rotation frequencies)

Partial RoPE (p-RoPE) rotates only a fraction of each head's channels and leaves the rest position-free.

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 6{,}144$. In formula form:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $12$. Each routed expert has width $d_{ff}^{(e)} = 1{,}024$. The router also sees 128 identity (zero-compute) experts, $\mathrm{FFN}_j(x) = x$, so a token that picks them spends less compute. The MoE is a shortcut branch: it reads the stream earlier in the block and its output is added at the end of the block, so it runs in parallel with the attention sublayers (section 5).

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 12),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x)
$$

where

- $s_j$: router score of expert $j$
- $W_r$: router weight matrix
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Pre-norm: each sublayer reads a normalized copy of the residual stream and adds its output back:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Mix}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{MoE}\big(\mathrm{RMSNorm}(u^{(\ell)})\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Shortcut MoE

The MoE branch reads the stream part-way through the block, and its output is added only at the end, so it overlaps with the dense sublayers in between:

$$
h^{(\ell)} = \mathrm{DenseSublayers}\big(h^{(\ell-1)}\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{\text{mid}})\big)
$$

where

- $\mathrm{DenseSublayers}$: the block's attention and dense-FFN sublayers
- $h^{\text{mid}}$: residual stream part-way through the block

**Why this design:** Starting the MoE early and adding its result late lets its expert communication overlap with the dense sublayers, which hides most of the MoE latency.

### 6. Layer stack

Layer mix: **14 logical layers / 28 MLA sublayers**.

$$
h^{(14)} = \big(\mathrm{Block}_{14} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 16,128 cached values over all layers, 31.5 KiB in bf16.

For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Model configuration](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/main/config.json)
- [Technical report](https://arxiv.org/abs/2601.21204)
- [Model license](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/main/README.md)
- [Estimate memory for LongCat-Flash-Lite 68.5B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=longcat-flash-lite-68-5b-a3b)

---
Source: [LongCat-Flash-Lite (68.5B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/longcat-flash-lite-68-5b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
