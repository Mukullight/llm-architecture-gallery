# Qwen4 (35B-A3B)

**Alibaba Cloud** · Released 2026-12-03 · #141 of 152 (oldest → newest)

> Qwen4 is a vision-language MoE. Its text decoder repeats three Gated DeltaNet layers followed by one Qwen Sparse Attention layer ten times. Each layer uses 8 of 256 routed experts and one shared expert per token.

[![Qwen4 (35B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen4-35b-a3b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen4-35b-a3b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 35B core, 3B active (8.6% active), plus 20B n-gram embeddings and 2B MTP |
| Context (tokens) | 1,048,576 native |
| Vocabulary | 248,320 (padded) |
| License | Apache License 2.0 |
| Model release date | 2026-12-03 |
| Decoder type | Sparse hybrid |
| Attention | 3:1 Gated DeltaNet and Qwen Sparse Attention (QSA). QSA uses 16 query heads and 2 KV heads. |
| Layer mix | 30 Gated DeltaNet + 10 QSA |
| KV cache / token (bf16) | 20.625 KiB (main keys and values plus pooled indexer keys) · Very low |
| Key detail | Each gated residual read applies RMSNorm to the four residual branches before mixing them. At layer 2, bigram and trigram embeddings add information about nearby tokens. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Qwen confirms pretraining. The token count for this checkpoint is undisclosed. ([Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)) |
| Post-training methods | Not disclosed Qwen identifies the released weights as post-trained. The model card does not specify the methods. ([Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)) |
| AA Intelligence Index v5.1 | Total score 23.9 Knowledge Work 45.7 Coding 18.1 Science 4.0 General 27.9 |
| AA Intelligence Index v5.0.2 | Total score 24.7 Knowledge Work 44.3 Coding 18.1 Science 8.5 General 27.9 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart below redraws the architecture diagram as the path a token takes through the model.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 40 |
| $n_h$ (query heads) | 16 |
| $n_{kv}$ (KV heads) | 2 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| $\lvert V\rvert$ (vocabulary) | 248k |
| Context | 1M |
| KV cache per token | 10,560 values over all layers (20.625 KiB in bf16) |

From the architecture diagram:

- 3:1 pattern of Gated DeltaNet (16 QK heads, 32 V heads) and Qwen Sparse Attention (16 Q heads, 2 KV heads); QK-Norm and partial RoPE in QSA layers only
- QSA: each query attends to all tokens in selected complete micro-blocks plus visible tokens in its current block
- Gated Residual with 4 branches: GR Read RMSNorms each branch and takes an element-wise gated average as the sublayer input; GR Write adds R_i <- R_i + s_i y to every branch; final GR read before the output layer
- N-gram embedding (20B, bigrams/trigrams) at layer 2; MoE: 8 of 256 routed experts plus 1 shared

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>248k × 2,048"]
  NG["N-gram / Engram lookup<br/>hashed recent tokens"] -.-> BLK
  subgraph BLK["Decoder block × 40"]
    direction TB
    R1["GR read<br/>4 branches → 1"]
    N1["RMSNorm 1"]
    R1 --> N1
    M1a["Gated DeltaNet"]
    N1 -- "3 of every 4 layers" --> M1a
    M1b["Gated grouped-query attention<br/>16 query heads / 2 KV heads<br/>QK-Norm, partial RoPE, sparse (indexer top-k)"]
    N1 -- "every 4th layer" --> M1b
    A1(["GR write"])
    M1a --> A1
    M1b --> A1
    R2["GR read<br/>4 branches → 1"]
    N2["RMSNorm 2"]
    R2 --> N2
    F1["MoE (SwiGLU experts)<br/>8 of 256 routed + 1 shared"]
    N2 --> F1
    A2(["GR write"])
    F1 --> A2
    A1 --> R2
    A1 -. residual .-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> GRF["Final GR read"]
  GRF --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 248k logits"]
  OUT --> P("softmax → next-token probabilities")
  FN -.-> MTP["MTP / draft head<br/>predicts tokens further ahead"]
```

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 248k and $d_{\text{model}} = 2{,}048$.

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

### 3. Token mixers

Qwen4 (35B-A3B) interleaves softmax attention with linear-time mixers: *3:1 Gated DeltaNet and Qwen Sparse Attention (QSA). QSA uses 16 query heads and 2 KV heads.*.

#### Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $16$ query heads map onto $2$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

$$
Q_i = \bar h\, W^Q_i,\quad K_{g(i)} = \bar h\, W^K_{g(i)},\quad V_{g(i)} = \bar h\, W^V_{g(i)},\qquad W^{Q,K,V} \in \mathbb{R}^{d_{\text{model}} \times d_h}
$$

$$
S_i = \frac{Q_i K_{g(i)}^{\top}}{\sqrt{d_h}} + M,\qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
O_i = \mathrm{softmax}(S_i)\, V_{g(i)},\qquad \mathrm{Attn}(\bar h) = [O_1;\dots;O_{n_h}]\, W^O
$$

where

- $Q_i$: queries of head $i$ (one $d_h$-wide row per token)
- $\bar h$: normalized copy of the residual stream, the input a sublayer actually reads
- $W^Q_i, W^K, W^V$: learned query / key / value projections, $d_{\text{model}} \times d_h$ each
- $K_{g(i)}$: keys read by query head $i$
- $g(i)$: index of the KV head that query head $i$ shares
- $V_{g(i)}$: values read by query head $i$
- $d_h$: width of one attention head
- $S_i$: attention scores (logits) of head $i$, one per query-key pair
- ${}^{\top}$: transpose
- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $s$: position of an earlier token (a key position), $s \le t$
- $O_i$: output of head $i$: attention-weighted sum of values
- $\mathrm{softmax}$: exponentiates scores and normalizes them to weights that sum to 1
- $\mathrm{Attn}$: the attention sublayer
- $[\,\cdot\,;\cdot\,]$: concatenation of the head outputs
- $n_h$: number of query heads
- $W^O$: output projection that maps the concatenated heads back to $d_{\text{model}}$

**Why this design:** Grouped-query attention sits between MHA and MQA: groups of query heads share one KV head, so the KV cache shrinks by $n_h / n_{kv}$ while quality stays close to full multi-head attention.

#### Position: RoPE

RoPE rotates each 2-D pair of query/key channels by an angle proportional to the position. The score $q_t^\top k_s$ then depends only on the offset $t-s$:

$$
\mathrm{RoPE}(x, t)_{[2j,2j+1]} = \begin{pmatrix}\cos t\theta_j & -\sin t\theta_j\\ \sin t\theta_j & \cos t\theta_j\end{pmatrix}\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix},\qquad \theta_j = b^{-2j/d_h}
$$

where

- $\mathrm{RoPE}$: rotary position embedding (rotates channel pairs by a position-dependent angle)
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
- $k$: key vector of one head

**Why this design:** Normalizing queries and keys bounds the attention logits, which prevents a few huge scores from saturating the softmax and keeps large-scale training stable.

#### Output gate (gated attention)

A sigmoid gate computed from the input scales each head's output element-wise before $W^O$:

$$
\tilde O_i = O_i \odot \sigma(\bar h\, W^{G}_i),\qquad \mathrm{Attn}(\bar h) = [\tilde O_1;\dots;\tilde O_{n_h}]\,W^O
$$

where

- $\tilde O_i$: head output after the sigmoid gate
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $W^{G}_i$: gate projection of head $i$

**Why this design:** The gate lets each head switch its output off for tokens where it is not useful. This adds a cheap non-linearity and removes the need for heads to dump attention on a dummy token.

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
- $o_t$: attention (or memory read-out) output of token $t$

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

#### Token mixer: Gated DeltaNet (linear attention with the delta rule)

A $d_k \times d_v$ state matrix replaces the KV cache. The delta rule overwrites the value stored at key $k_t$, with strength $\beta_t$, and a gate $\alpha_t$ decays old memory:

$$
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^{\top}\big) + \beta_t\, v_t k_t^{\top},\qquad o_t = S_t\, q_t
$$

$$
\alpha_t, \beta_t \in (0,1),\quad \lVert q_t\rVert = \lVert k_t\rVert = 1,\qquad \mathrm{out}_t = \big(\mathrm{RMSNorm}(o_t) \odot \mathrm{SiLU}(g_t)\big)W^O
$$

where

- $S_t$: recurrent state matrix ($d_k \times d_v$) that replaces the KV cache
- $\alpha_t$: decay gate: how much old memory survives
- $a_t$: data-dependent decay of the state, between 0 and 1
- $\beta_t$: write strength of the delta-rule update
- $k_t$: key of token $t$ (where to write in the state)
- $v_t$: value vector of token $t$
- $q_t$: query of token $t$ (what to read from the state)
- $\lVert\cdot\rVert$: Euclidean length of a vector
- $\mathrm{out}$: the sublayer's output
- $\mathrm{SiLU}$: sigmoid-weighted linear unit, $\chi\,\sigma(\chi)$
- $g_t$: output gate computed from the token

**Why this design:** Plain linear attention only adds to its memory, so it fills up with noise. The delta rule first removes what is stored at key $k_t$, then writes the new value, and the decay gate forgets old content, so the fixed-size state behaves like an editable memory.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases:

$$
\mathrm{FFN}(x) = \big(\mathrm{SiLU}(x W_1) \odot x W_3\big) W_2,\qquad \mathrm{SiLU}(\chi) = \chi\,\sigma(\chi)
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$
- $\chi$: argument of the activation function

**Why this design:** The gate branch decides, per hidden unit, how much of the up-projection passes through. Gated MLPs consistently beat plain ones at the same parameter count.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. A shared expert always runs.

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

### Gated residuals

The residual is split into 4 branches. GR Read normalizes each branch and takes a gated average as the sublayer input; GR Write adds the output back to every branch with a scalar gate:

$$
x^{\text{in}} = \sum_{b=1}^{4} \sigma(g_b) \odot \mathrm{RMSNorm}(r_b),\qquad r_b \leftarrow r_b + s_b\, F(x^{\text{in}})
$$

where

- $x^{\text{in}}$: sublayer input collapsed from the parallel residual branches
- $g_b$: learned read gate of branch $b$
- $r_b$: the $b$-th residual branch
- $s_b$: learned write gate of branch $b$
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** Reading a gated mix of several branches and writing back with per-branch gates gives the model learned control over how information flows across depth.

### 6. Layer stack

Layer mix: **30 Gated DeltaNet + 10 QSA**. With a 3:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 4 = 0$, and the linear-time mixer otherwise.

$$
h^{(40)} = \big(\mathrm{Block}_{40} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 10,560 cached values over all layers, 20.625 KiB in bf16.

Across the 10 QSA layers, the keys and values add 20 KiB per token. One 128-element indexer key per four tokens adds another 0.625 KiB on average. The estimate excludes fixed DeltaNet state and the incomplete four-token block. Recurrent layers keep a fixed-size state instead, whatever the context length.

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

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/) · [Qwen Sparse Attention](https://sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention/) · [Gated Residuals](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/) · [PLE](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/) · [MTP](https://sebastianraschka.com/llm-architecture-gallery/mtp/)

## Further reading and tools

- [Architecture source](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)
- [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- [Model license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- [Estimate memory for Qwen4 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=qwen4-35b-a3b)
- [Measured RAM and Speed](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html#measured-ram-and-speed)

---
Source: [Qwen4 (35B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
