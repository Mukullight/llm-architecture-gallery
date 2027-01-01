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

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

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

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>121k × 3,072"]
  NG["N-gram / Engram lookup<br/>hashed recent tokens"] -.-> BLK
  subgraph BLK["Decoder block × 42"]
    direction TB
    R1["iHC read<br/>4 branches → 1"]
    N1["Pre-RMSNorm 1"]
    R1 --> N1
    M1["Gated MLA (latent attention)<br/>partial RoPE, sinks, sparse (indexer top-k)<br/>local (window 512) and global layers"]
    N1 --> M1
    P1["Post-RMSNorm 1"]
    M1 --> P1
    A1(["iHC write<br/>to all branches"])
    P1 --> A1
    R2["iHC read<br/>4 branches → 1"]
    N2["Pre-RMSNorm 2"]
    R2 --> N2
    F1["LatentMoE (SwiGLU experts)<br/>16 of 512 routed + 1 shared<br/>expert width 1,536<br/>latent width 1,536<br/>layer 1: dense FFN (13,824)"]
    N2 --> F1
    P2["Post-RMSNorm 2"]
    F1 --> P2
    A2(["iHC write<br/>to all branches"])
    P2 --> A2
    A1 --> R2
    A1 -. residual .-> A2
  end
  EMB --> R1
  EMB -. residual .-> A1
  A2 --> HD["iHC head (4 → 1)"]
  HD --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 121k logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Tencent Hy4.1-flash (220B-A12B)

This section follows the sentence *The cat sat on the mat* through Tencent Hy4.1-flash (220B-A12B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Tencent Hy4.1-flash (220B-A12B) uses a subword (BPE-style) tokenizer with about 121k entries. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 3,072 numbers per vocabulary entry, so it is 121k × 3,072 and holds about 371.7M parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 3{,}072$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

A second lookup adds hashed n-gram embeddings: the ids of the last few tokens are hashed together (for *mat*, the pair `␣the ␣mat`) and the matching rows of extra tables are added to the token's vector.

#### Step 3. Add position information

No position vector is added to the embedding. Position enters inside every attention layer as rotary position embedding (RoPE): each query and key vector is cut into pairs of numbers, and each pair is rotated by an angle equal to the token's position times a fixed frequency.

With head width $d_h$ there are $d_h/2$ pairs. Pair $j$ turns at frequency $\theta_j = b^{-2j/d_h}$, where the base $b$ is a fixed hyperparameter (10,000 in the original RoPE; long-context models use larger bases).

Toy example: the pair $(1, 0)$ rotated by 2 radians becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$. Because the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$, their dot product only depends on the difference, $4\theta_j$: attention sees how far apart the tokens are, not where they are. Fast pairs tell nearby tokens apart, slow pairs track long distances.

Tencent Hy4.1-flash (220B-A12B) rotates only part of each head (partial RoPE); the remaining dimensions carry no position and compare content only.

Because keys are stored as a compressed latent, RoPE is applied to a separate, narrow slice of each query and key (the decoupled RoPE part of MLA) so the latent itself stays position-free.

#### Step 4. Normalize

Tencent Hy4.1-flash (220B-A12B) uses **RMSNorm**. Each sublayer is wrapped on both sides: a norm on its input and another on its output before the residual add (sandwich norm). Counting the final norm before the output layer, that is 169 norm layers, each with its own 3,072 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

#### Step 5. Mix information across tokens

In an attention layer of Tencent Hy4.1-flash (220B-A12B), each token is projected to a query, a key and a value. Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Sliding-window layers only look back 512 tokens. With 6 tokens the window changes nothing, but a token at position 5,000 in a local layer would see only the last 512 tokens; the global layers still see everything.

A sigmoid output gate then scales each head's output between 0 and 1 before the heads are concatenated.

Learned attention sinks add one extra score per head that belongs to no token, so a head can put weight there when nothing is relevant.

The mixer's output (shape $6 \times 3{,}072$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through a feed-forward network on its own; tokens do not interact here. In the first 1 layer this is a dense SiLU network ($6 \times 3{,}072 \to 6 \times 13{,}824 \to 6 \times 3{,}072$).

The other layers use a mixture of experts: 512 expert networks of width 1,536. A router scores every expert for every token and keeps the top 16, plus 1 shared expert that every token uses.

Toy example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3. Their weights are renormalized to $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, and the output is $0.5625 \cdot \mathrm{FFN}_1(x) + 0.4375 \cdot \mathrm{FFN}_3(x)$. *mat* may pick completely different experts. In Tencent Hy4.1-flash (220B-A12B), only 16 of 512 experts run per token, so most parameters sit idle for any one token.

Toy values: $\mathrm{SiLU}(2) = 2\,\sigma(2) \approx 1.762$ and $\mathrm{SiLU}(-2) \approx -0.238$. In the gated version the activated value multiplies a second projection: with gate input 2 and up value 0.5 the unit outputs $1.762 \times 0.5 = 0.881$.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Tencent Hy4.1-flash (220B-A12B) repeats the block 42 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Tencent Hy4.1-flash (220B-A12B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (3,072 × 121k). The result is one logit per vocabulary entry for each of the 6 positions: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 7,296 numbers per token across all layers, so our 6-token sentence occupies 43,776 cached numbers (85.5 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. A hashed n-gram embedding adds context from the preceding tokens at an early layer: Here $|V| \approx$ 121k and $d_{\text{model}} = 3{,}072$.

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

**Why this design:** Rotating queries and keys makes their dot product depend on the distance $t-s$ rather than on absolute positions, so the same weights work at every position and attention naturally favours relative offsets.

#### Sliding-window attention

Sliding-window (local) layers mask every key more than $w$ positions back. Global layers keep the full causal mask:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

where

- $M$: causal mask: $0$ where the key is not in the future ($s \le t$), $-\infty$ otherwise
- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

#### Attention sinks

A learned per-head logit $\zeta_i$ joins the softmax denominator, so a head can put weight on "nothing":

$$
A_{i,ts} = \frac{e^{S_{i,ts}}}{e^{\zeta_i} + \sum_{s'} e^{S_{i,ts'}}}
$$

where

- $A_{i,ts}$: attention weight of head $i$ from query $t$ to key $s$
- $e$: Euler's number (base of the natural exponential)
- $S_i$: attention scores (logits) of head $i$, one per query-key pair
- $\zeta_i$: learned sink logit of head $i$ (attention mass that goes nowhere)
- $a_i$: learned read-gate logit of branch $i$
- $s'$: summation index running over all key positions

**Why this design:** A head that has nothing useful to attend to can park its weight on the sink instead of on an arbitrary real token, which keeps the outputs of other tokens clean.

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

Several consecutive layers reuse the same selected set $\mathcal{S}_t$, so the indexer runs only once per group.

**Why this design:** Only a small fraction of past tokens matter for any one query. A cheap indexer finds them, so the expensive attention runs over $k$ tokens instead of the whole context.

### 4. Feed-forward: SwiGLU

A gated MLP: $W_1, W_3 \in \mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d_{\text{model}}}$, with no biases. Here $d_{\text{model}} = 3{,}072$, $d_{ff} = 13{,}824$. It is used in the first 1 layer, before the MoE layers begin. In formula form:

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

Each MoE layer holds $512$ expert FFNs (SwiGLU). A router scores them and sends each token to the top $16$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 1{,}536$. LatentMoE runs the routed experts in a narrower latent space, down-projecting the token first and up-projecting the expert sum. Here the latent width is $d_{\ell} = 1{,}536$ (from $d_{\text{model}} = 3{,}072$). The shared expert stays at full width.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{512},\, 16),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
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

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Identity hyper-connections (iHC)

The residual stream is kept as $n = 4$ parallel branches $r_1..r_4$. iHC Read RMSNorms the 4-branch state and collapses it with one scalar gate per branch. iHC Write adds the sublayer output to every branch with its own scalar gate. Unlike mHC there is no branch-mixing matrix $\mathcal{H}^{\text{res}}$:

$$
x^{\text{in}} = \sum_{i=1}^{4} \sigma(a_i)\, \mathrm{RMSNorm}(r)_i,\qquad r_i \leftarrow r_i + s_i\, F(x^{\text{in}}),\quad i = 1..4
$$

where

- $x^{\text{in}}$: sublayer input collapsed from the parallel residual branches
- $r$: rank index
- $r_i$: the $i$-th residual branch
- $s_i$: learned write gate of branch $i$
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** Several residual branches give the network more room to route information across depth. Keeping every branch's update a plain gated addition makes this cheaper than a full mixing matrix.

### 6. Layer stack

Layer mix: **2 sparse MLA + 10 × (3 sliding-window MLA + 1 sparse MLA)**.

KV cache per token (from the gallery's memory calculator): 7,296 cached values over all layers, 14.25 KiB in bf16.

Each layer stores a 512-element MLA latent and a 64-element rotary key per retained token. The 12 global layers also store one 128-element indexer key per four tokens. The 30 sliding-window layers each retain up to 512 tokens. DFly2.1 reuses the backbone's cache. For MLA layers the cache is $d_c + d_R$ values per layer, not $2\,n_{kv} d_h$.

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
- $\tau$: sampling temperature (lower is more deterministic)

Training minimizes next-token cross-entropy, $\mathcal{L} = -\frac{1}{T}\sum_t \log P(x_{t+1}\mid x_{\le t})$.

**Why this design:** Projecting onto the vocabulary and applying softmax turns the final hidden state into a probability for every possible next token. Training pushes up the probability of the token that actually came next.

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [LatentMoE](https://sebastianraschka.com/llm-architecture-gallery/latent-moe/) · [MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [DSA](https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/) · [IndexShare](https://sebastianraschka.com/llm-architecture-gallery/indexshare/) · [Gated Attention](https://sebastianraschka.com/llm-architecture-gallery/gated-attention/)

## Further reading and tools

- [Model configuration](https://huggingface.co/tencent/Hy4.1-flash/blob/main/config.json)
- [Model license](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE)
- [Estimate memory for Tencent Hy4.1-flash 220B-A12B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=tencent-hy4-1-flash-220b-a12b)

---
Source: [Tencent Hy4.1-flash (220B-A12B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/tencent-hy4-1-flash-220b-a12b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
