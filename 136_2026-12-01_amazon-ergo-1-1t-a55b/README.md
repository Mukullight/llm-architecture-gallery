# Amazon Ergo (1.1T-A55B)

**Amazon** · Released 2026-12-01 · #136 of 152 (oldest → newest)

> Amazon Ergo pairs three 512-token sliding-window attention layers with one global layer. The first of its 64 decoder blocks uses a dense feed-forward network. Each of the other 63 activates eight routed experts and one shared expert per token.

[![Amazon Ergo (1.1T-A55B) architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/amazon-ergo-1-1t-a55b.webp)

*Diagram © Sebastian Raschka, shown from the original gallery.*

## Architecture and specifications

| Field | Value |
|---|---|
| Scale | 1.1T total, 55B active (5.0% active) |
| Context (tokens) | 1,048,576 |
| Vocabulary | 262,144 |
| License | Amazon Ergo Open-Weights License |
| Model release date | 2026-12-01 |
| Decoder type | Sparse MoE |
| Attention | GQA with 64 query heads, 8 KV heads, and Q/K RMSNorm. Local layers use RoPE and global layers use NoPE. |
| Layer mix | 48 sliding-window GQA + 16 global GQA |
| KV cache / token (bf16) | 256 KiB · High |
| Key detail | The sigmoid router reads all 8,192 input dimensions and selects 8 of 256 routed experts. Each expert applies ReLU² and RMSNorm. The model adds the shared expert’s output to the weighted sum of routed outputs. |

## Training and benchmarks

| Field | Value |
|---|---|
| Pretraining data | Not disclosed Amazon reports more than 10T tokens of text training data, including source code, technical documentation, web text, and synthetic text. The pretraining-only token count is undisclosed. ([Amazon public summary of training content, sections 1.3 and 2.5](https://huggingface.co/Amazon-FMR/Ergo/blob/main/Amazon_Ergo_Public_Summary_of_Training_Content.pdf)) |
| Post-training methods | Not disclosed Amazon confirms safety post-training for the released checkpoint. It has not disclosed the training algorithms. ([Amazon Ergo model card, safety and privacy](https://huggingface.co/Amazon-FMR/Ergo#safety-and-privacy), [Amazon Ergo release announcement](https://www.aboutamazon.com/amazon-ergo)) |
| AA Intelligence Index v5.1 | Total score 34.8 Knowledge Work 52.8 Coding 36.8 Science 12.3 General 37.3 |
| AA Intelligence Index v5.0.2 | Total score 38.0 Knowledge Work 51.0 Coding 36.8 Science 26.9 General 37.3 |

<!-- math-overview:start -->
## Math overview

Notation follows [Inside the Transformer](https://factity.github.io/safe-ai/interp_test). $h^{(\ell)} \in \mathbb{R}^{T\times d_{\text{model}}}$ is the residual stream after layer $\ell$, $\bar h$ its normalized copy, $n_h$ the number of query heads, $n_{kv}$ the number of key/value heads, $d_h$ the head width, and $|V|$ the vocabulary size. The numbers below are read off this model's architecture diagram.

**How to read this overview.** Each numbered section follows one stage of the forward pass, in the order a token meets it. Under each group of equations, a *where* list names every symbol the first time it appears, and a *Why this design* note explains what problem the component solves. The flowchart redraws the architecture diagram as the path a token takes through the model, and the step-by-step walkthrough follows one sentence from raw text to next-token probabilities with this model's real sizes.

| Quantity | Value |
|---|---|
| $d_{\text{model}}$ (embedding width) | 8,192 |
| $L$ (decoder layers) | 64 |
| $n_h$ (query heads) | 64 |
| $n_{kv}$ (KV heads) | 8 |
| $d_h$ (head width) | 128 |
| $w$ (sliding window) | 512 tokens |
| $d_{ff}$ (dense FFN width) | 32,768 |
| Experts per MoE layer | 8 of 256 routed + 1 shared |
| $d_{ff}^{(e)}$ (expert width) | 4,096 |
| Dense-FFN layers before MoE | 1 |
| $\lvert V\rvert$ (vocabulary) | 262,144 |
| Context | 1M |
| KV cache per token | 131,072 values over all layers (256 KiB in bf16) |

From the architecture diagram:

- 3 local layers then 1 global (48 local + 16 global); 512-token sliding window; local RoPE, global NoPE; 64 query heads, 8 KV heads, 128 dims per head; learned Q/K RMSNorm
- Pre- and post-RMSNorm around each sublayer, then a learned gated blend into the residual
- Block 1 dense ReLU² FFN (width 32,768); blocks 2-64 MoE with 8 of 256 routed experts (width 4,096) plus 1 shared (width 8,192); each ReLU² FFN ends with an output RMSNorm; 55B of 1.1T active (5.0%)

### Layer flow (from the diagram)

Solid arrows are the main data path; dotted arrows are residual (skip) connections or side paths.

```mermaid
flowchart TB
  IN("Tokenized text") --> EMB["Token embedding<br/>262,144 × 8,192"]
  subgraph BLK["Decoder block × 64"]
    direction TB
    N1["Pre-RMSNorm 1"]
    M1a["Grouped-query attention<br/>64 query heads / 8 KV heads<br/>QK-Norm, RoPE / NoPE<br/>local (window 512)"]
    N1 -- "3 of every 4 layers" --> M1a
    M1b["Grouped-query attention<br/>64 query heads / 8 KV heads<br/>QK-Norm, RoPE / NoPE<br/>global (full context)"]
    N1 -- "every 4th layer" --> M1b
    P1["Post-RMSNorm 1"]
    M1a --> P1
    M1b --> P1
    A1(["gated blend"])
    P1 --> A1
    N2["Pre-RMSNorm 2"]
    F1["MoE (ReLU² MLP experts)<br/>8 of 256 routed + 1 shared<br/>expert width 4,096<br/>layer 1: dense FFN (32,768)"]
    N2 --> F1
    P2["Post-RMSNorm 2"]
    F1 --> P2
    A2(["gated blend"])
    P2 --> A2
    A1 --> N2
    A1 -. residual .-> A2
  end
  EMB --> N1
  EMB -. residual .-> A1
  A2 --> FN["Final RMSNorm"]
  FN --> OUT["Linear output layer<br/>→ 262,144 logits"]
  OUT --> P("softmax → next-token probabilities")
```

### Step-by-step walkthrough: one sentence through Amazon Ergo (1.1T-A55B)

This section follows the sentence *The cat sat on the mat* through Amazon Ergo (1.1T-A55B), one operation at a time. The sizes are this model's own, read from its diagram. The small vectors in the examples are made-up toy numbers, kept to 4 dimensions so every step can be checked by hand.

#### Step 1. Tokenize the text

The model never sees letters. A tokenizer first turns the text into UTF-8 bytes, then cuts it into subword pieces using merge rules learned once, before training (byte-pair encoding, BPE). BPE starts from single bytes and repeatedly glues together the pair that was most frequent in the tokenizer's training text. For example, if it learned the merges `c`+`a` → `ca` and then `ca`+`t` → `cat`, the three bytes of *cat* become one piece. The leading space is usually part of the piece (written ␣ here).

Amazon Ergo (1.1T-A55B) uses a subword (BPE-style) tokenizer with $\lvert V\rvert = 262{,}144$. Common English words are single pieces, so our sentence becomes 6 tokens:

| Position $t$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Piece | `The` | `␣cat` | `␣sat` | `␣on` | `␣the` | `␣mat` |
| Token id | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ |

Each id is just an integer row number between 0 and $\lvert V\rvert - 1$ (the exact numbers depend on the tokenizer). `The` and `␣the` get different ids because capitalization and the leading space differ. A rarer word is split into several pieces, for example *tokenization* → `token` + `ization`. Many models also put a special beginning-of-sequence token in front, which would make $T = 7$; we keep $T = 6$ below.

#### Step 2. Look up the embeddings

The embedding matrix $W_E$ has one row of 8,192 numbers per vocabulary entry, so it is 262,144 × 8,192 and holds 2.15B parameters. Looking up the 6 token ids picks 6 rows, giving a $6 \times 8{,}192$ matrix: one vector per token.

Toy example with a 4-dimensional embedding: if row $x_1$ (`␣cat`) of $W_E$ is $[0.1,\ -0.3,\ 0.8,\ 0.05]$, then the vector for *cat* is exactly that row. Nothing is computed; it is a table lookup, and training moves these rows so that tokens used in similar ways end up with similar vectors.

#### Step 3. Add position information

No position vector is added to the embedding. Position enters inside every attention layer as rotary position embedding (RoPE): each query and key vector is cut into pairs of numbers, and each pair is rotated by an angle equal to the token's position times a fixed frequency.

With head width $d_h = 128$ there are 64 pairs. Pair $j$ turns at frequency $\theta_j = b^{-2j/d_h}$, where the base $b$ is a fixed hyperparameter (10,000 in the original RoPE; long-context models use larger bases). For *sat* at position $t = 2$, taking $b = 10{,}000$:

- pair $j = 0$: $\theta_0 = 1$, angle $= 2 \times 1 = 2$ radians (about 115°), a fast rotation;
- pair $j = 32$: $\theta_{32} = 0.01$, angle $= 0.02$ radians;
- pair $j = 63$: $\theta_{63} \approx 1.15 \times 10^{-4}$, almost no rotation.

Toy example: the pair $(1, 0)$ rotated by 2 radians becomes $(\cos 2, \sin 2) = (-0.416,\ 0.909)$. Because the query of *mat* is rotated by $5\theta_j$ and the key of *cat* by $1\theta_j$, their dot product only depends on the difference, $4\theta_j$: attention sees how far apart the tokens are, not where they are. Fast pairs tell nearby tokens apart, slow pairs track long distances.

Some layers skip RoPE entirely (NoPE layers, see the diagram notes); they rely on the causal mask alone, which still tells each token which tokens came before it.

#### Step 4. Normalize

Amazon Ergo (1.1T-A55B) uses **RMSNorm**. Each sublayer is wrapped on both sides: a norm on its input and another on its output before the residual add (sandwich norm). Counting the final norm before the output layer, that is 257 norm layers, each with its own 8,192 learned gains $\gamma$.

Toy example with $x = [2,\ -1,\ 0,\ 3]$: the root mean square is $\sqrt{(4 + 1 + 0 + 9)/4} = \sqrt{3.5} = 1.871$. Dividing gives $[1.069,\ -0.535,\ 0,\ 1.604]$, which is then multiplied element-wise by $\gamma$ (all ones at initialization). The direction of the vector is kept; only its overall size is reset. A tiny $\varepsilon$ (around $10^{-6}$) inside the square root avoids dividing by zero.

QK-Norm adds one more RMSNorm inside attention, applied to every query and key head vector (128 numbers each) before the dot product, which keeps attention scores from growing too large.

#### Step 5. Mix information across tokens

In an attention layer of Amazon Ergo (1.1T-A55B), the normalized $6 \times 8{,}192$ matrix is projected to queries of shape $6 \times 64 \times 128$ and keys and values of shape $6 \times 8 \times 128$ (tokens × heads × head width); every 8 query heads share one key/value head (GQA). Each head then scores every pair of tokens with a scaled dot product $q_t \cdot k_s / \sqrt{d_h}$.

The causal mask removes future tokens: *cat* (position 1) may look only at *The* and *cat*, while *mat* (position 5) may look at all six. So each head fills only the lower triangle of a 6 × 6 score table.

Toy example for *mat* in one head: scores $[2.0,\ 1.0,\ 0.5,\ 0.0,\ 0.2,\ 1.5]$ against *The cat sat on the mat*. Softmax exponentiates and normalizes them to weights $[0.4,\ 0.15,\ 0.09,\ 0.05,\ 0.07,\ 0.24]$, which sum to 1. The head's output for *mat* is the weighted average of the six value vectors, so here it draws mostly on *The*, *mat* and *cat*.

Sliding-window layers only look back 512 tokens. With 6 tokens the window changes nothing, but a token at position 5,000 in a local layer would see only the last 512 tokens; the global layers still see everything.

The mixer's output (shape $6 \times 8{,}192$) is added to the residual stream: toy example $[1.0,\ 2.0,\ -0.5,\ 0.3] + [0.1,\ -0.3,\ 0.2,\ 0.0] = [1.1,\ 1.7,\ -0.3,\ 0.3]$. The original vector is kept and only nudged, which keeps a clean path through all the layers.

#### Step 6. Transform each token with the feed-forward network

Each token now passes through a feed-forward network on its own; tokens do not interact here. In the first 1 layer this is a dense ReLU² network ($6 \times 8{,}192 \to 6 \times 32{,}768 \to 6 \times 8{,}192$).

The other layers use a mixture of experts: 256 expert networks of width 4,096. A router scores every expert for every token and keeps the top 8, plus 1 shared expert that every token uses.

Toy example with 4 experts and top-2: router scores $[0.9,\ 0.2,\ 0.7,\ 0.1]$ for *cat* keep experts 1 and 3. Their weights are renormalized to $0.9/1.6 = 0.5625$ and $0.7/1.6 = 0.4375$, and the output is $0.5625 \cdot \mathrm{FFN}_1(x) + 0.4375 \cdot \mathrm{FFN}_3(x)$. *mat* may pick completely different experts. In Amazon Ergo (1.1T-A55B), only 8 of 256 experts run per token, so most parameters sit idle for any one token.

Toy values: $\mathrm{ReLU}(2)^2 = 4$ and $\mathrm{ReLU}(-2)^2 = 0$, so negative inputs switch a unit off completely.

Its output is added to the residual stream exactly like the mixer output. Steps 4 to 6 form one block, and Amazon Ergo (1.1T-A55B) repeats the block 64 times, each time with its own weights.

#### Step 7. Dropout (training only)

The diagram shows no dropout, and large pretraining runs like Amazon Ergo (1.1T-A55B)'s normally set it to $p = 0$: the model sees most of its training text only once, so overfitting is not the problem dropout was designed to fix. When dropout is used, it zeroes each number independently with probability $p$ and divides the survivors by $1 - p$.

Toy example with $p = 0.25$: the vector $[0.5,\ 1,\ -0.2,\ 0.8]$ with random keep-mask $[1,\ 0,\ 1,\ 1]$ becomes $[0.667,\ 0,\ -0.267,\ 1.067]$ (kept values × $1/0.75$). At inference dropout is always switched off.

#### Step 8. Predict the next token

After the last block a final norm is applied and each of the 6 vectors is multiplied by the output matrix $W_U$ (8,192 × 262,144). The result is a $6 \times 262{,}144$ table of logits: position $t$ scores every candidate for token $t + 1$. During generation only the last row, the one for *mat*, is used.

Toy example with three candidates after *mat*: logits `.` = 3.1, `␣and` = 2.0, `␣today` = 1.2. Softmax gives probabilities $[0.67,\ 0.22,\ 0.1]$. With temperature $\tau = 0.7$ (divide logits by 0.7 first) they sharpen to $[0.78,\ 0.16,\ 0.05]$. The sampler draws one token, appends it to the input and runs again for the next token.

During training the target is the real next token. If the model gave the correct token `.` probability 0.67, the loss for that position is $-\ln 0.67 = 0.4$; the loss is averaged over all 6 positions and all training text, and gradient descent adjusts every weight above to lower it.

While generating, the keys and values of past tokens are cached so they are not recomputed: 131,072 numbers per token across all layers, so our 6-token sentence occupies 786,432 cached numbers (1,536 KiB in bf16).

### 1. Token embedding

Each token id $x_t$ selects one row of the learned embedding matrix. No position vector is added here; position enters inside attention. Here $|V| \approx$ 262,144 and $d_{\text{model}} = 8{,}192$.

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

Query heads share key/value heads in groups: $64$ query heads map onto $8$ KV heads, and query head $i$ reads KV head $g(i) = \lfloor i\, n_{kv} / n_h \rfloor$. Each head has width $d_h = 128$. Here $\bar h$ is the normalized residual stream and $M$ is the causal mask.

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

#### Sliding-window attention

Local and global layers alternate 3:1: 3 sliding-window layers for every 1 global layer. Sliding-window layers mask every key more than $w$ positions back:

$$
M^{\text{local}}_{ts} = \begin{cases} 0 & t - w < s \le t \\ -\infty & \text{otherwise}\end{cases},\qquad w = 512
$$

where

- $M^{\text{local}}$: sliding-window mask: keeps only the last $w$ keys
- $w$: sliding-window size in tokens

**Why this design:** Most useful context is local. Restricting most layers to a window of $w$ tokens keeps their cost and cache constant in the context length, while the few global layers still connect distant tokens.

### 4. Feed-forward: ReLU² MLP

An ungated MLP with a squared ReLU. Here $d_{\text{model}} = 8{,}192$, $d_{ff} = 32{,}768$. It is used in the first 1 layer, before the MoE layers begin. An output RMSNorm follows $W_2$ in every ReLU² FFN. In formula form:

$$
\mathrm{FFN}(x) = \big(\max(0,\, x W_1)\big)^2\, W_2
$$

where

- $\mathrm{FFN}$: feed-forward network (section 4)
- $W_1, W_3$: up (and gate) projections, $d_{\text{model}} \to d_{ff}$
- $W_2$: down projection, $d_{ff} \to d_{\text{model}}$

**Why this design:** Squared ReLU is cheap, produces very sparse activations, and trains well without a separate gate projection.

### 4b. Mixture of experts

Each MoE layer holds $256$ expert FFNs (ReLU² MLP). A router scores them and sends each token to the top $8$. A shared expert always runs. The first layer keeps a dense FFN. Each routed expert has width $d_{ff}^{(e)} = 4{,}096$.

$$
s_j = \sigma(x\, e_j),\qquad \mathcal{T} = \mathrm{TopK}(\{s_j\}_{j=1}^{256},\, 8),\qquad g_j = \frac{s_j}{\sum_{j'\in\mathcal{T}} s_{j'}}
$$

$$
\mathrm{MoE}(x) = \sum_{j\in\mathcal{T}} g_j\, \mathrm{FFN}_j(x) + \mathrm{FFN}_{\text{shared}}(x)
$$

where

- $s_j$: router score of expert $j$
- $\sigma(\cdot)$: logistic sigmoid, $\sigma(a) = 1/(1+e^{-a})$, squashing a gate into $(0,1)$
- $e_j$: learned router vector of expert $j$
- $\mathcal{T}$: set of experts chosen for the token
- $\mathrm{TopK}$: keeps the highest-scoring entries
- $g_j$: gate weight of chosen expert $j$ (normalized router score)
- $\mathrm{MoE}$: mixture-of-experts layer (section 4b)
- $\mathrm{FFN}_j$: routed expert $j$ (a small FFN)
- $\mathrm{FFN}_{\text{shared}}$: shared expert(s) that process every token

**Why this design:** An MoE layer stores many expert FFNs but runs only $k$ of them per token, so total capacity grows with $E$ while compute per token stays close to that of one small FFN. A shared expert learns what every token needs, leaving the routed experts free to specialise.

### 5. Decoder block and residual stream

$\mathrm{Mix}$ is the layer's token mixer from section 3. Sandwich norm: each sublayer is normalized both before and after, then added to the residual stream:

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{Norm}\big(\mathrm{Mix}(\mathrm{Norm}(h^{(\ell-1)}))\big),\qquad h^{(\ell)} = u^{(\ell)} + \mathrm{Norm}\big(\mathrm{MoE}(\mathrm{Norm}(u^{(\ell)}))\big)
$$

where

- $u^{(\ell)}$: residual stream after the token mixer and before the feed-forward sublayer
- $\ell$: layer index
- $\mathrm{Norm}$: the model's normalization layer (RMSNorm unless stated otherwise)
- $\mathrm{Mix}$: the layer's token mixer (attention or a recurrent mixer, section 3)

**Why this design:** The residual stream is a running sum that every sublayer reads from and writes to. Adding outputs instead of replacing the state keeps a direct gradient path from the loss to every layer, and normalizing the sublayer inputs (pre-norm) keeps deep stacks stable.

### Gated residual blend

The residual add is a learned gated blend rather than a plain sum. Each sublayer has its own gate vector $g$:

$$
h \leftarrow h + g \odot \mathrm{Norm}\big(F(\mathrm{Norm}(h))\big),\qquad g \text{ learned}
$$

where

- $h$: the token's residual-stream vector being updated in place
- $g$: learned residual gate vector
- $F, F_\ell$: a sublayer function (attention, mixer or FFN/MoE)

**Why this design:** A learned gate controls how much each sublayer changes the stream, which helps very deep or very wide models keep a stable signal scale.

### 6. Layer stack

Layer mix: **48 sliding-window GQA + 16 global GQA**. With a 3:1 ratio, layer $\ell$ uses global attention when $\ell \bmod 4 = 0$, and the sliding-window attention otherwise.

$$
h^{(64)} = \big(\mathrm{Block}_{64} \circ \cdots \circ \mathrm{Block}_1\big)\big(h^{(0)}\big)
$$

where

- $\mathrm{Block}_\ell$: decoder block $\ell$
- $\circ$: function composition (apply right to left)

KV cache per token (from the gallery's memory calculator): 131,072 cached values over all layers, 256 KiB in bf16.

Keeping every token in all 64 layers uses 256 KiB per token. Once the 48 local layers fill their 512-token windows, only the 16 global layers grow, by 64 KiB per additional token.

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

<!-- math-overview:end -->

## Related concepts

[RMSNorm](https://sebastianraschka.com/llms-from-scratch/ch04/09_rmsnorm/) · [MoE](https://sebastianraschka.com/llm-architecture-gallery/moe/) · [GQA](https://sebastianraschka.com/llm-architecture-gallery/gqa/) · [SWA](https://sebastianraschka.com/llm-architecture-gallery/swa/) · [QK-Norm](https://sebastianraschka.com/llm-architecture-gallery/qk-norm/) · [RoPE](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings) · [NoPE](https://sebastianraschka.com/llm-architecture-gallery/nope/)

## Further reading and tools

- [Model configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json)
- [Technical report](https://www.aboutamazon.com/amazon-ergo)
- [Model license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md)
- [Estimate memory for Amazon Ergo 1.1T-A55B](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/?model=amazon-ergo-1-1t-a55b)

---
Source: [Amazon Ergo (1.1T-A55B) fact sheet](https://sebastianraschka.com/llm-architecture-gallery/models/amazon-ergo-1-1t-a55b/) in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).
