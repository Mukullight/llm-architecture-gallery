# Ling 2.6 (1T)

**InclusionAI** · Released 2026-04-23 · #66 of 152 (oldest → newest)

> Ling 2.5 successor that keeps the Lightning Attention and MLA hybrid stack while adding an MTP layer for multi-token prediction.

[![Ling 2.6 (1T) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/ling-2-6-1t.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1T total, 63B active (6.3% active) |
| Context (tokens) | 262,144 |
| License | MIT License |
| Model release date | 2026-04-23 |
| Decoder type | Sparse hybrid |
| Attention | Lightning Attention plus MLA |
| Layer mix | 10 MLA + 70 Lightning Attention + 1 MTP layer |
| KV cache / token (bf16) | 11.25 KiB · Very low |
| Key detail | Keeps the 7:1 linear-attention/MLA ratio and adds one multi-token-prediction layer for speculative decoding. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | ~9.6T additional tokens Architectural migration and continued pretraining from the Ling 2.0 base; the inherited base training is separate from this budget. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| Post-training methods | SFT, RLVR, Distillation SFT and specialist RL include verifiable reasoning and tool-use rewards. Specialist capabilities are then distilled into a unified Ling 2.6 model. ([Technical report](https://arxiv.org/html/2606.15079v1)) |
| AA Intelligence Index v4.3.2 | Total score 17.0 General N/A Scientific 4.5 Coding N/A Agents N/A |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 80 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| Dense-FFN layers before MoE | 4 |
| $\lvert V\rvert$ (vocabulary) | 157k |
| Context | 262,144 |
| KV cache per token | 5,760 values over all layers (11.25 KiB in bf16) |

From the architecture diagram:

- Ling 2.5 layout: 7 Lightning Attention-2 layers then 1 MLA layer; QK-Norm; partial RoPE only in MLA layers
- First 4 layers dense FFN, then MoE with 256 routed + 1 shared expert, about 63B active
- Adds 1 extra MTP layer for multi-token prediction

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>157k × 8,192"]
  subgraph BLK["Decoder block × 80"]
    direction TB
    N1["RMSNorm 1"]
    M1a["Lightning attention"]
    N1 -- "7 of every 8 layers" --> M1a
    M1b["MLA (latent attention)<br/>partial RoPE"]
    N1 -- "every 8th layer" --> M1b
    A1(("⊕"))
    M1a --> A1
    M1b --> A1
    N2["RMSNorm 2"]
    F1["MoE (SwiGLU experts)<br/>8 of 256 routed + 1 shared<br/>layers 1–4: dense FFN"]
    N2 --> F1
    A2(("⊕"))
    F1 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 157k logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 157k and $d_{\text{model}} = 8{,}192$.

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

### 3. Token mixers

Ling 2.6 (1T) interleaves softmax attention with linear-time mixers: *Lightning Attention plus MLA*.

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

#### Token mixer: Lightning Attention (linear attention)

Softmax is removed, so attention becomes a running sum of outer products with decay $\rho$. Lightning Attention computes it block-wise (intra-block masked, inter-block recurrent):

$$
S_t = \rho\, S_{t-1} + k_t^{\top} v_t,\qquad o_t = q_t\, S_t
$$

where

- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $\rho$: decay of the running linear-attention sum
- $k_t$: key of token $t$ (where to write in the state)
- $v_t$: value vector of token $t$
- $o_t$: attention (or memory read-out) output of token $t$
- $q_t$: query of token $t$ (what to read from the state)

**Why this design:** Dropping the softmax lets attention be computed as a running sum, so cost grows linearly with context. Block-wise computation keeps it fast on GPUs.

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
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs. The first 4 layers keep a dense FFN.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

where

- $s_j$: router score of expert $j$
- $W_r$: router weight matrix
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token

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

### 6. Layer stack

Layer mix: **10 MLA + 70 Lightning Attention + 1 MTP layer**. With a 7:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 8 = 0$, and the linear-time mixer otherwise.

$$
h^{(80)} = \big(\mathrm{Block}_{80} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 5,760 cached values over all layers, 11.25 KiB in bf16.

For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings)

## Further reading and tools

- [Model configuration](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/config.json)
- [Technical report](https://huggingface.co/inclusionAI/Ling-2.6-1T)
- [Model license](https://huggingface.co/inclusionAI/Ling-2.6-1T/blob/main/README.md)
- [Estimate memory for Ling 2.6 1T](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=ling-2-6-1t)

---
Source: [Ling 2.6 (1T) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/ling-2-6-1t/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
