# North Mini Code (30B-A3B)

**Cohere** · Released 2026-06-05 · #80 of 152 (oldest → newest)

> Cohere's compact agentic coding MoE adapts the parallel Cohere2-MoE block to a 30B total, 3B active model.

[![North Mini Code (30B-A3B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/north-mini-code.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 30B total, 3B active (10% active) |
| Context (tokens) | 256K input, 64K output |
| Vocabulary | 262,144 |
| License | Apache License 2.0 |
| Model release date | 2026-06-05 |
| Decoder type | Sparse MoE |
| Attention | 8:1 GQA with 3:1 sliding-window/global attention |
| Layer mix | 36 sliding-window + 13 global GQA/MoE |
| KV cache / token (bf16) | 98 KiB · Moderate |
| Key detail | Runs attention and MoE in parallel, with RoPE in sliding-window layers, NoPE in global layers, and top-8 routing over 128 experts. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed The model card and release article do not report a pretraining token count. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| Post-training methods | SFT, RLVR Two-stage cascaded SFT followed by asynchronous RL with verifiable rewards for coding agents. ([Training overview](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)) |
| AA Intelligence Index v5.1 | Total score 3.3 Knowledge Work 0.6 Coding 0.1 Science 0.0 General 12.3 |
| AA Intelligence Index v5.0.2 | Total score 3.4 Knowledge Work 0.7 Coding 0.1 Science 0.4 General 12.3 |
| AA Intelligence Index v4.3.2 | Total score 9.9 General 15.9 Scientific 5.7 Coding 19.6 Agents 0.2 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 2,048 |
| $L$ (decoder layers) | 49 |
| $n_h$ (query heads) | 32 |
| $n_{kv}$ (KV heads) | 4 |
| $d_{ff}$ (dense FFN width) | 3,072 |
| Experts per MoE layer | 8 of 128 routed |
| $d_{ff}^{(e)}$ (expert width) | 768 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 262k |
| Context | 256k input, 64k max output |
| Embedding / output | tied |
| KV cache per token | 50,176 values over all layers (98 KiB in bf16) |

From the architecture diagram:

- Parallel block: one RMSNorm feeds attention and MoE side by side; both join the residual in one add
- GQA and sliding-window attention in a 3:1 ratio; RoPE in local layers, NoPE in global layers
- First block dense (FFN 3,072); then 8 of 128 routed experts, no shared expert, about 3B of 30B active

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262k × 2,048"]
  subgraph BLK["Decoder block × 49"]
    direction TB
    N1["RMSNorm"] --> M1["Grouped-query attention<br/>32 query heads / 4 KV heads<br/>RoPE / NoPE<br/>local (sliding window) + global layers"]
    N1 --> F1["MoE (SwiGLU experts)<br/>8 of 128 routed<br/>expert width 768<br/>layer 1: dense FFN (3,072)"]
    M1 --> A1(("⊕"))
    F1 --> A1
  end
  EMB --> N1
  EMB -. residual .-> A1
  A1 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer (tied to embedding)<br/>→ 262k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through North Mini Code (30B-A3B)

This section follows the sentence *The cat sat on the mat* through North Mini Code (30B-A3B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

North Mini Code (30B-A3B) uses a subword (BPE-style) tokenizer with about 262k entries. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 2,048 numbers per vocabulary entry, so it is 262k × 2,048 and holds about 536.6M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 2{,}048$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

No position vector is added to the embedding. Position enters inside every attention layer as rotary position embedding (RoPE): each query and key vector is cut into pairs of numbers, and each pair is rotated by an angle equal to the token's position times a fixed frequency.

With head width $d_h = 64$ there are 32 pairs. Pair $j$ turns at frequency $\theta_j = b^{-2j/d_h}$, where the base $b$ is a fixed hyperparameter (10,000 in the original RoPE; long-context models use larger bases). For *sat* at position $t = 2$, taking $b = 10{,}000$:

- pair $j = 0$: $\theta_0 = 1$, angle $= 2 \times 1 = 2$ radians (about 115°), a fast rotation;
- pair $j = 16$: $\theta_{16} = 0.01$, angle $= 0.02$ radians;
- pair $j = 31$: $\theta_{31} \approx 1.33 \times 10^{-4}$, almost no rotation.

Toy example: the pair $(1, 0)$ rotated by 2 radians becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$. Because the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$, their dot product only depends on the difference, $4\theta_j$: attention sees how far apart the tokens are, not where they are. Fast pairs tell nearby tokens apart, slow pairs track long distances.

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone, which still tells each token which tokens came before it.

#### Step 4. Normalize

North Mini Code (30B-A3B) uses **RMSNorm**. Each block has a single norm whose output feeds attention and the feed-forward network in parallel. Counting the final norm before the output layer, that is 50 norm layers, each with its own 2,048 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

In an attention layer of North Mini Code (30B-A3B), the normalized $6 \times 2{,}048$ matrix is projected to queries of shape $6 \times 32 \times 64$ and keys and values of shape $6 \times 4 \times 64$ (tokens × heads × head width); every 8 query heads share one key/value head (GQA). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Sliding-window layers only look back $w$ tokens. With 6 tokens the window changes nothing, but a token at position 5,000 in a local layer would see only the last $w$ tokens; the global layers still see everything.

The mixer's output (shape $6 \times 2{,}048$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through a feed-forward network on its own; tokens do not interact here. In the first 1 layer this is a dense SiLU network ($6 \times 2{,}048 \to 6 \times 3{,}072 \to 6 \times 2{,}048$).

The other layers use a mixture of experts: 128 expert networks of width 768. A router scores every expert for every token and keeps the top 8.

Toy example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3. Their weights are renormalized to $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, and the output is $0.5625 \cdot \mathrm{FFN}_1(x) + 0.4375 \cdot \mathrm{FFN}_3(x)$. *mat* may pick completely different experts. In North Mini Code (30B-A3B), only 8 of 128 experts run per token, so most parameters sit idle for any one token.

Toy values: $\mathrm{SiLU}(2) = 2\,\sigma(2) \approx 1.762$ and $\mathrm{SiLU}(-2) \approx -0.238$. In the gated version the activated value multiplies a second projection: with gate input 2 and up value 0.5 the unit outputs $1.762 \times 0.5 = 0.881$.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and North Mini Code (30B-A3B) repeats the block 49 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like North Mini Code (30B-A3B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (2,048 × 262k), which is the transposed embedding matrix (tied weights), so no extra parameters are needed. The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 50,176 numbers per token across all layers, so our 6-token sentence occupies 301,056 cached numbers (588 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262k and $d_{\text{model}} = 2{,}048$.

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

### 3. Attention: GQA (grouped-query attention)

Query heads share key/value heads in groups: $32$ query heads map onto $4$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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
- $t$: position of the current token (the query position)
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
- $j$: index: channel pair, expert, block, hash table or update step, depending on the equation
- $\theta_j$: rotation frequency of channel pair $j$
- $b$: RoPE base (sets the range of rotation frequencies)

NoPE layers skip the rotation entirely. Their attention learns position only from the causal mask.

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases}
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 2{,}048$, $d_{ff} = 3{,}072$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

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

Each MoE layer holds $128$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $8$. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 768$.

$$
s_j = \mathrm{softmax}_j(x\, W_r),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{128},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

$\mathrm{Mix}$ is the layer's token mixer from section 3. Parallel block: one RMSNorm feeds both the attention and the MoE, and both outputs join the residual stream in a single add:

$$
h^{(\ell)} = h^{(\ell-1)} + \mathrm{Attn}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big) + \mathrm{MoE}\big(\mathrm{RMSNorm}(h^{(\ell-1)})\big)
$$

where

- $\ell$: layer index

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### 6. Layer stack

Layer mix: **36 sliding-window + 13 global GQA/MoE**. With a 8:1 ratio, layer $\ell$ uses full (softmax) attention when $\ell \bmod 9 = 0$, and the cheaper mixer otherwise.

$$
h^{(49)} = \big(\mathrm{Block}_{49} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 50,176 cached values over all layers, 98 KiB in bf16.

### 7. Unembedding and next-token probability

The embedding is tied, so $W_U = W_E^{\top}$. The final normalized hidden state is projected to vocabulary logits, then sampled with temperature $\tau$:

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

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/) · [SiLU](https://sebastianraschka.com/llms-from-scratch/ch04/11_silu/)

## Further reading and tools

- [Model configuration](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/config.json)
- [Technical report](https://huggingface.co/blog/CohereLabs/introducing-north-mini-code)
- [Model license](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/main/README.md)
- [Estimate memory for North Mini Code 30B-A3B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=north-mini-code-30b-a3b)

---
Source: [North Mini Code (30B-A3B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/north-mini-code-30b-a3b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
